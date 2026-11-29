//! Feed the published fixed-batch FP32 graph through the same backend hook as
//! the upstream browser. Rust retains the observation encoder and action map.
use crate::Result;
use ort::{ep, session::Session, value::TensorRef};
use splendor_agents::{
    neural::action_index,
    transfer::{self, Model},
};
use splendor_core::{Action, Observation, Rng};
use std::cell::RefCell;

struct Backend {
    session: Session,
    batch: usize,
    padded: Vec<f32>,
    calls: [u64; 9],
}
thread_local! { static BACKEND: RefCell<Option<Backend>> = const { RefCell::new(None) }; }
const FEATURES: usize = 31 * 48;

pub fn call_histogram() -> [u64; 9] {
    BACKEND.with_borrow(|cell| cell.as_ref().unwrap().calls)
}

pub fn open(library: &str, graph: &str, cuda: bool) -> Result<(&'static Model, usize)> {
    let env = ort::init_from(library)?.build()?;
    let mut builder = Session::builder(&env)?.with_intra_threads(1)?;
    if cuda {
        builder = builder.with_execution_providers([ep::CUDA::default()
            .with_tf32(false)
            .build()
            .error_on_failure()])?;
    }
    let session = builder.commit_from_file(graph)?;
    let shape = session.inputs()[0]
        .dtype()
        .tensor_shape()
        .ok_or("expected tokens")?;
    let batch = match &shape[..] {
        [b @ (1 | 8), 31, 48] => *b as usize,
        _ => return Err("expected fixed B1 or B8 champion tokens".into()),
    };
    BACKEND.with(|s| {
        s.replace(Some(Backend {
            session,
            batch,
            padded: vec![0.; batch * FEATURES],
            calls: [0; 9],
        }))
    });
    Ok((
        Box::leak(Box::new(Model::with_entity_backend(infer))),
        batch,
    ))
}

fn infer(tokens: &[f32], count: usize) -> Vec<([f32; 81], [f32; 2])> {
    BACKEND.with_borrow_mut(|cell| {
        let b = cell.as_mut().unwrap();
        assert!((1..=b.batch).contains(&count) && tokens.len() == count * FEATURES);
        b.calls[count] += 1;
        let input = if count == b.batch {
            tokens
        } else {
            b.padded[..tokens.len()].copy_from_slice(tokens);
            b.padded[tokens.len()..].fill(0.);
            &b.padded
        };
        let input = TensorRef::from_array_view(([b.batch, 31, 48], input)).expect("entity tokens");
        let out = b
            .session
            .run(ort::inputs![input])
            .expect("SplendoRust inference");
        let logits = out["logits"].try_extract_tensor::<f32>().unwrap().1;
        let values = out["values"].try_extract_tensor::<f32>().unwrap().1;
        let rows = logits[..count * 81]
            .chunks_exact(81)
            .zip(values[..count * 2].chunks_exact(2));
        rows.map(|(policy, value)| {
            assert!(policy.iter().chain(value).all(|x| x.is_finite()));
            (policy.try_into().unwrap(), value.try_into().unwrap())
        })
        .collect()
    })
}

pub fn greedy(model: &Model, o: &Observation, legal: &[Action], rng: &mut Rng) -> Action {
    let (native, _) =
        model.infer_with_context(&transfer::encode(o, rng), &transfer::public_context(o));
    let logits = transfer::policy_logits(&native);
    // First maximum in upstream order. No search, safe-choice filter or value lookahead.
    *legal
        .iter()
        .rev()
        .max_by(|&&a, &&b| {
            logits[action_index(a).unwrap()].total_cmp(&logits[action_index(b).unwrap()])
        })
        .unwrap()
}
