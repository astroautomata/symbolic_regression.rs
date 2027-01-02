use dynamic_expressions::GradContext;
use dynamic_expressions::expression::{Metadata, PostfixExpr};
use dynamic_expressions::node::PNode;
use fastrand::Rng;
use ndarray::{Array1, Array2};

use super::common::{D, T, TestOps};
use crate::Options;
use crate::adaptive_parsimony::RunningSearchStatistics;
use crate::dataset::{Dataset, TaggedDataset};
use crate::operator_library::OperatorLibrary;
use crate::pop_member::{Evaluator, PopMember};
use crate::population::Population;
use crate::single_iteration::{IterationCtx, optimize_and_simplify_population};
use crate::stop_controller::StopController;

#[test]
fn sweep_refreshes_complexity_and_cost_of_simplified_members() {
    let n_rows = 8;
    let x = Array2::from_shape_fn((1, n_rows), |(_, row)| row as T);
    // The member fits exactly, so constant optimization cannot improve it and score it again.
    let y = Array1::from_shape_fn(n_rows, |row| row as T + 3.0);
    let dataset = Dataset::new(x, y);
    let data = TaggedDataset::new(&dataset, None);
    let options = Options::<T, D> {
        operators: OperatorLibrary::sr_default::<TestOps, D>(),
        optimizer_probability: 1.0,
        parsimony: 0.1,
        use_baseline: false,
        ..Default::default()
    };

    // x0 + (1 + 2)
    let add = <TestOps as dynamic_expressions::OperatorSet>::lookup_with_arity("+", 2).unwrap();
    let plus = PNode::Op { arity: 2, op: add.id };
    let nodes = vec![
        PNode::Var { feature: 0 },
        PNode::Const { idx: 0 },
        PNode::Const { idx: 1 },
        plus,
        plus,
    ];
    let expr = PostfixExpr::<T, TestOps, D>::new(nodes, vec![1.0, 2.0], Metadata::default());
    let mut evaluator = Evaluator::new(n_rows);
    let mut member = PopMember::from_expr(expr, dataset.n_features, &options);
    member.evaluate(&data, &options, &mut evaluator);
    assert_eq!(member.complexity, 5);

    let mut pop = Population::new(vec![member]);
    let stats = RunningSearchStatistics::new(options.maxsize, 100_000);
    let controller = StopController::from_options(&options);
    let mut ctx = IterationCtx::<T, TestOps, D> {
        rng: &mut Rng::with_seed(0),
        full_dataset: data,
        curmaxsize: options.maxsize,
        stats: &stats,
        options: &options,
        evaluator: &mut evaluator,
        grad_ctx: &mut GradContext::new(n_rows),
        controller: &controller,
        _ops: core::marker::PhantomData,
    };
    optimize_and_simplify_population(&mut pop, &mut ctx, data);

    let member = &pop.members[0];
    assert_eq!(member.expr.nodes.len(), 3);
    assert_eq!(member.complexity, 3);
    let mut scored_again = member.clone();
    scored_again.evaluate(&data, &options, &mut evaluator);
    assert_eq!(member.cost, scored_again.cost);
}
