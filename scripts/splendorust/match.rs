//! SplendoRust referees the deal, rules, actions and result.
//! C++ sees only the actor Observation, not deck order, setup seed or private referee state.
mod champion;
mod network;
use serde_json::{Value, json};
use splendor_core::{
    Action, ActionSet, GameState, NONE, Observation, Phase,
    data::{CARDS, NOBLES},
};
use std::{error::Error, fs, pin::Pin, sync::OnceLock, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[cxx::bridge(namespace = "duel")]
mod ffi {
    struct Conditions {
        setup: u64,
        sml_seat: u8,
        turn_ms: u32,
        cap: u32,
        greedy: bool,
        leaf_batch: u32,
        sml_tactics: String,
        actor_id: String,
        sml_provider: String,
        sml_threads: u32,
        sml_reserve_ms: f64,
        // PUCT simulations per decision; zero uses the clock.
        sml_budget: u32,
        sr_cuda: bool,
        sr_iterations: u32,
        sr_threads: u32,
        sr_reserve_ms: f64,
    }
    struct Seat {
        tokens: [u8; 6],
        bonuses: [u8; 5],
        score: u8,
        noble_count: u8,
        // tier zero = empty; otherwise NONE card = concealed from viewer.
        tier: [u8; 3],
        card: [u8; 3],
        concealed: [bool; 3],
    }
    struct Board {
        ply: u32,
        actor: u8,
        cleanup: bool,
        final_round: bool,
        bank: [u8; 6],
        market: [u8; 12],
        nobles: [u8; 3],
        unknown: [bool; 90],
        deck: [u8; 3],
        seats: [Seat; 2],
    }
    enum Kind {
        Take,
        ReserveMarket,
        ReserveDeck,
        BuyMarket,
        BuyReserve,
        Cleanup,
    }
    struct Choice {
        kind: Kind,
        slot: u8,
        delta: [i8; 6],
        payment: [u8; 5],
        returned: [u8; 6],
        noble: u8,
        simulations: u32,
        model_simulations: u32,
        // Policy decides CLEANUP after the turn's search deadline.
        expired: bool,
    }
    unsafe extern "C++" {
        include!("player.hpp");
        type Player;
        fn choose(
            self: Pin<&mut Player>,
            b: &Board,
            deadline_ms: f64,
            warm: bool,
        ) -> Result<Choice>;
    }
    extern "Rust" {
        fn now_ms() -> f64;
        fn game(
            player: Pin<&mut Player>,
            catalog: &str,
            weights: &str,
            ort: &str,
            conditions: &Conditions,
        ) -> Result<String>;
    }
}

fn now_ms() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.
}

struct Catalog {
    cards: [u8; 90],
    nobles: [u8; 10],
}
impl Catalog {
    fn read(path: &str) -> Result<Self> {
        let v: Value = serde_json::from_slice(&fs::read(path)?)?;
        let colors = ["white", "blue", "green", "red", "black"];
        let ids = |rows: &Value, expected: Vec<Value>| -> Result<Vec<u8>> {
            let rows = rows.as_array().ok_or("missing catalog rows")?;
            if rows.len() != expected.len() {
                return Err("catalog size mismatch".into());
            }
            expected
                .iter()
                .map(|want| {
                    let mut matches = rows
                        .iter()
                        .filter_map(|r| r.as_array())
                        .filter(|r| r.get(1..) == want.as_array().map(Vec::as_slice));
                    let id = matches
                        .next()
                        .and_then(|r| r[0].as_u64())
                        .ok_or("catalog entry mismatch")?;
                    if matches.next().is_some() || id >= rows.len() as u64 {
                        return Err("ambiguous catalog entry".into());
                    }
                    Ok(id as u8)
                })
                .collect()
        };
        Ok(Self {
            cards: ids(
                &v["cards"],
                CARDS
                    .iter()
                    .map(|c| json!([c.tier + 1, colors[c.bonus as usize], c.points, c.cost]))
                    .collect(),
            )?
            .try_into()
            .unwrap(),
            nobles: ids(&v["nobles"], NOBLES.iter().map(|n| json!([3, n])).collect())?
                .try_into()
                .unwrap(),
        })
    }
    fn board(&self, o: &Observation) -> ffi::Board {
        assert_eq!(o.viewer, o.current);
        let mut unknown = [true; 90];
        let mut locate = |id: u8| {
            if id == NONE {
                NONE
            } else {
                let id = self.cards[id as usize];
                unknown[id as usize] = false;
                id
            }
        };
        let market = o.market.map(&mut locate);
        let seats = std::array::from_fn(|i| {
            let p = &o.players[i];
            for id in 0..90 {
                if p.owned & (1 << id) != 0 {
                    locate(id);
                }
            }
            ffi::Seat {
                tokens: p.tokens,
                bonuses: p.bonuses,
                score: p.score,
                noble_count: p.nobles.count_ones() as u8,
                card: p.reserved.map(|r| locate(r.card)),
                tier: std::array::from_fn(|j| {
                    if j < o.reserved_counts[i] as usize {
                        p.reserved[j].tier + 1
                    } else {
                        0
                    }
                }),
                concealed: p.reserved.map(|r| !r.public),
            }
        });
        let initial = o.nobles | o.players[0].nobles | o.players[1].nobles;
        let mut nobles = [NONE; 3];
        for (slot, id) in (0..10).filter(|id| initial & (1 << id) != 0).enumerate() {
            if o.nobles & (1 << id) != 0 {
                nobles[slot] = self.nobles[id];
            }
        }
        ffi::Board {
            ply: o.turns,
            actor: o.current,
            final_round: o.final_round,
            cleanup: o.phase != Phase::Main,
            bank: o.bank,
            market,
            nobles,
            unknown,
            deck: o.remaining,
            seats,
        }
    }
}

// sml commits primary payment and normalized take/return up front. Reservation cleanup waits for
// the visible draw.
#[derive(Default)]
struct Continuations {
    pay: Option<Action>,
    give: Option<Action>,
    noble: Option<Action>,
}
impl Continuations {
    fn action(
        &mut self,
        c: &ffi::Choice,
        o: &Observation,
        legal: &[Action],
        cat: &Catalog,
    ) -> Result<Action> {
        use ffi::Kind;
        Ok(match c.kind {
            Kind::Take => {
                let held = o.players[o.current as usize].token_count();
                let (take, give) = legal
                    .iter()
                    .find_map(|a| {
                        let Action::Take(t) = a else { return None };
                        let mut give = [0; 6];
                        for i in 0..6 {
                            give[i] =
                                u8::try_from(t.get(i).copied().unwrap_or(0) as i8 - c.delta[i])
                                    .ok()?;
                        }
                        (give.iter().sum::<u8>()
                            == (held + t.iter().sum::<u8>()).saturating_sub(10))
                        .then_some((*a, give))
                    })
                    .ok_or("no official take/return realizes sml delta")?;
                if give != [0; 6] {
                    self.give = Some(Action::Return(give));
                }
                take
            }
            Kind::ReserveMarket => Action::ReserveVisible(c.slot),
            Kind::ReserveDeck => Action::ReserveDeck(c.slot),
            Kind::BuyMarket | Kind::BuyReserve => {
                self.pay = Some(Action::Pay(c.payment));
                if c.kind == Kind::BuyMarket {
                    Action::BuyVisible(c.slot)
                } else {
                    Action::BuyReserved(c.slot)
                }
            }
            Kind::Cleanup => {
                if c.noble != NONE {
                    let n = cat
                        .nobles
                        .iter()
                        .position(|&id| id == c.noble)
                        .ok_or("unknown noble")? as u8;
                    // The referee automatically claims a unique noble after a return.
                    self.noble = Some(Action::Noble(n));
                }
                if o.phase == Phase::Return {
                    Action::Return(c.returned)
                } else {
                    self.noble.take().ok_or("missing noble")?
                }
            }
            _ => return Err("unknown sml move".into()),
        })
    }
}

fn game(
    mut player: Pin<&mut ffi::Player>,
    catalog: &str,
    weights: &str,
    ort: &str,
    conditions: &ffi::Conditions,
) -> Result<String> {
    let ffi::Conditions {
        setup,
        sml_seat,
        turn_ms,
        cap,
        greedy,
        sr_cuda: cuda,
        sr_iterations,
        sr_threads,
        sml_reserve_ms,
        sr_reserve_ms,
        ..
    } = *conditions;
    let budget = f64::from(turn_ms);
    let reserve_ok = |ms: f64| (0. ..budget).contains(&ms);
    if sml_seat > 1
        || turn_ms == 0
        || !(1..=124).contains(&cap)
        || sr_iterations == 0
        || sr_threads == 0
        || !reserve_ok(sml_reserve_ms)
        || !reserve_ok(sr_reserve_ms)
    {
        return Err("invalid match conditions".into());
    }
    let cat = Catalog::read(catalog)?;
    let (model, sr_batch) = network::open(ort, weights, cuda, sr_threads)?;
    let mut rng = splendor_core::Rng::new(0x5352);
    let warm = GameState::new(2, 42)?;
    let mut legal = ActionSet::new();
    warm.legal_actions(&mut legal);
    let obs = warm.observe(0);
    player.as_mut().choose(&cat.board(&obs), 0., true)?;
    network::greedy(model, &obs, &legal, &mut splendor_core::Rng::new(42));
    let warm_calls = network::call_histogram();
    let mut sr = champion::bot(model, sr_iterations, sr_batch, now_ms)?;
    // Same hard limit; each side reserves time for its own in-flight work.
    let (sml_search_ms, sr_search_ms) = (budget - sml_reserve_ms, budget - sr_reserve_ms);
    let mut state = GameState::new(2, setup)?;
    let mut turns = Vec::new();
    let (reason, winners) = 'game: loop {
        if let Some(r) = state.outcome() {
            break ("target", r.winners);
        }
        if state.turns() == cap {
            break ("cap", 0);
        }
        let actor = state.current_player();
        let mut plan = Continuations::default();
        let start = now_ms();
        let deadline = start + sml_search_ms;
        sr.set_search_deadline(Some(start + sr_search_ms));
        let (mut simulations, mut model_simulations, mut expired) = (0, 0, 0);
        let before = sr.work_counts().0;
        let mut actions = Vec::new();
        let mut buy_available = false;
        loop {
            state.legal_actions(&mut legal);
            if legal.is_empty() {
                break 'game ("blocked", 0);
            }
            let o = state.observe(actor);
            if o.phase == Phase::Main {
                buy_available = legal
                    .iter()
                    .any(|a| matches!(a, Action::BuyVisible(_) | Action::BuyReserved(_)));
            }
            let a = if actor != usize::from(sml_seat) {
                if greedy && o.phase == Phase::Main {
                    network::greedy(model, &o, &legal, &mut rng)
                } else {
                    sr.select_action(&o, &legal)
                }
            } else {
                let committed = match o.phase {
                    Phase::Payment(_) => plan.pay.take(),
                    Phase::Return => plan.give.take(),
                    Phase::Noble => plan.noble.take(),
                    _ => None,
                };
                if let Some(a) = committed {
                    a
                } else if o.phase != Phase::Main && legal.len() == 1 {
                    legal[0]
                } else {
                    let c = player.as_mut().choose(&cat.board(&o), deadline, false)?;
                    simulations += c.simulations;
                    model_simulations += c.model_simulations;
                    expired += u32::from(c.expired);
                    plan.action(&c, &o, &legal, &cat)?
                }
            };
            let history = sr
                .wants_public_history()
                .then(|| state.observe(1 - usize::from(sml_seat)));
            state.apply_action(a)?;
            if let Some(b) = history {
                sr.observe_public_action(&b, a, &state.observe(b.viewer as usize));
            }
            let ms = now_ms() - start;
            actions.push(a);
            if state.current_player() != actor || ms > f64::from(turn_ms) {
                turns.push(
                    json!({"ms":ms,"sims": u64::from(simulations) + sr.work_counts().0-before, "model_sims":model_simulations,
                        "expired":expired, "buy_available":buy_available,
                        "actions":actions.iter().map(|a|format!("{a:?}")).collect::<Vec<_>>()}),
                );
                if ms > f64::from(turn_ms) {
                    break 'game ("timeout", 1 << (1 - actor));
                }
                break;
            }
        }
    };
    let end = state.observe(0);
    let calls = network::call_histogram();
    let hist: [u64; 9] = std::array::from_fn(|i| calls[i] - warm_calls[i]);
    let tactics: Value = serde_json::from_str(&conditions.sml_tactics)?;
    Ok(json!({"sr_batch":sr_batch, "sr_iterations":sr_iterations, "sr_threads":sr_threads, "sml_threads":conditions.sml_threads, "sml_budget":conditions.sml_budget, "sr_calls_by_rows":hist, "sml_tactics":tactics, "sml_search_ms":sml_search_ms, "sr_search_ms":sr_search_ms, "actor": conditions.actor_id, "leaf_batch":conditions.leaf_batch, "sml_provider":conditions.sml_provider,
        "sr_graphs":network::graph_names(), "seed":setup,"sml_seat":sml_seat,"turn_ms":turn_ms,"mode":if greedy {"greedy"} else {"search"},"sr_provider":if cuda {"cuda"} else {"cpu"},"cap":cap,"reason":reason,"winner_mask":winners,
        "score":[end.players[0].score,end.players[1].score],"plies":state.turns(),"turns":turns}).to_string())
}
