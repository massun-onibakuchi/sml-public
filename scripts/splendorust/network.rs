use crate::Result;
use ort::{ep, session::Session, value::TensorRef};
use splendor_agents::{
    neural::action_index,
    transfer::{self, Model},
};
use splendor_core::{Action, Observation, Rng};
use std::cell::RefCell;

struct Graph {
    session: Session,
    batch: usize,
    name: String,
}
struct Backend {
    // Ascending batch sizes; the largest is the search wave.
    graphs: Vec<Graph>,
    padded: Vec<f32>,
    calls: [u64; 9],
}
thread_local! { static BACKEND: RefCell<Option<Backend>> = const { RefCell::new(None) }; }
const FEATURES: usize = 31 * 48;

pub fn call_histogram() -> [u64; 9] {
    BACKEND.with_borrow(|cell| cell.as_ref().unwrap().calls)
}

pub fn graph_names() -> Vec<String> {
    BACKEND.with_borrow(|cell| cell.as_ref().unwrap().graphs.iter().map(|g| g.name.clone()).collect())
}

/// `graphs`: JSON list of published graphs for one weight file, at most one per batch size.
/// Use the smallest graph that fits the real rows to limit CPU padding.
pub fn open(
    library: &str,
    graphs: &str,
    cuda: bool,
    threads: u32,
) -> Result<(&'static Model, usize)> {
    let env = ort::init_from(library)?.build()?;
    let paths: Vec<String> = serde_json::from_str(graphs)?;
    let mut opened = Vec::new();
    for path in &paths {
        let mut builder = Session::builder(&env)?.with_intra_threads(threads as usize)?;
        if cuda {
            builder = builder.with_execution_providers([ep::CUDA::default()
                .with_tf32(false)
                .build()
                .error_on_failure()])?;
        }
        let mut session = builder.commit_from_file(path)?;
        let shape = session.inputs()[0]
            .dtype()
            .tensor_shape()
            .ok_or("expected tokens")?;
        let batch = match &shape[..] {
            [b @ (1 | 2 | 8), 31, 48] => *b as usize,
            _ => return Err("expected fixed B1, B2 or B8 champion tokens".into()),
        };
        let name = std::path::Path::new(path)
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("graph name")?
            .to_owned();
        // Warm each graph before timing: first inference allocates buffers and CUDA state.
        let zeros = vec![0f32; batch * FEATURES];
        session.run(ort::inputs![TensorRef::from_array_view(([batch, 31, 48], &zeros[..]))?])?;
        opened.push(Graph { session, batch, name });
    }
    opened.sort_by_key(|g| g.batch);
    if opened.first().is_none_or(|g| g.batch != 1)
        || opened.windows(2).any(|w| w[0].batch == w[1].batch)
    {
        return Err("expected a B1 graph and at most one graph per batch size".into());
    }
    let wave = opened.last().unwrap().batch;
    BACKEND.with(|s| {
        s.replace(Some(Backend {
            graphs: opened,
            padded: vec![0.; wave * FEATURES],
            calls: [0; 9],
        }))
    });
    Ok((
        Box::leak(Box::new(Model::with_entity_backend(infer))),
        wave,
    ))
}

fn infer(tokens: &[f32], count: usize) -> Vec<([f32; 81], [f32; 2])> {
    BACKEND.with_borrow_mut(|cell| {
        let b = cell.as_mut().unwrap();
        let g = b
            .graphs
            .iter_mut()
            .find(|g| count <= g.batch)
            .expect("rows exceed the search wave");
        assert!(count >= 1 && tokens.len() == count * FEATURES);
        b.calls[count] += 1;
        let input = if count == g.batch {
            tokens
        } else {
            b.padded[..tokens.len()].copy_from_slice(tokens);
            b.padded[tokens.len()..g.batch * FEATURES].fill(0.);
            &b.padded[..g.batch * FEATURES]
        };
        let input = TensorRef::from_array_view(([g.batch, 31, 48], input)).expect("entity tokens");
        let out = g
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
