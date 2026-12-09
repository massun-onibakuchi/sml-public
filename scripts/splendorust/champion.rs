//! Champion profile from upstream `web/public/champion.json`.
use crate::Result;
use splendor_agents::{
    Agent, PuctProfileOverrides, SearchConfig, SearchProfileOverrides, make_agent_with_profile,
    transfer::Model,
};

pub fn bot(
    model: &'static Model,
    iterations: u32,
    wave: usize,
    clock: fn() -> f64,
) -> Result<Box<dyn Agent>> {
    let mut agent = make_agent_with_profile(
        "flywheel-best",
        0x5352,
        &SearchConfig {
            iterations,
            depth: 64,
            ..Default::default()
        },
        Some(model),
        Some(SearchProfileOverrides {
            clock: Some(clock),
            world_pool: 3,
            gumbel_max_considered: 16,
            gumbel_cvisit: 50.,
            gumbel_cscale: 0.1,
            gumbel_noise: 0.,
            puct: Some(PuctProfileOverrides {
                cpuct: 0.4,
                fpu_reduction: 0.02965,
                dynamic_fpu: true,
                chance_universes: 3,
                uniform_prior: 0.,
                root_only: false,
            }),
        }),
    )?;
    agent.set_inference_batch_size(wave);
    Ok(agent)
}
