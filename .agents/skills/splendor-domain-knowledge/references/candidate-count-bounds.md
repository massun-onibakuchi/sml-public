# Maximum choices at one staged Splendor decision

For the [standard catalog](standard-catalog.md), **MAIN and CLEANUP are exact maxima**
over positions reachable from ordinary setup. The last three columns are separate
upper bounds on the take branch; their maxima need not occur at the widest MAIN.

| Players | MAIN choices | CLEANUP choices | Take choices within MAIN | Distinct take gains | Returns for one net gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | **290** | **12** | 168 | 29 | 15 |
| 3 | **329** | **12** | 203 | 31 | 15 |
| 4 | **353** | **18** | 235 | 31 | 15 |

**What counts as one choice.** MAIN commits a take's final token change (including its
return), a purchase's card and complete payment, or a reservation's face-up card or
blind tier. A take's gain is the positive part of its net change. CLEANUP, after any
refill or private draw, jointly chooses the reservation overflow return, if owed, and
the noble, if eligible. The revealed card is not a player choice.

The two-player **590** counts a different object: complete turns with blind reservations
included, equivalent take deltas merged, and returns and nobles committed in advance.
It is neither staged maximum. In particular, a reservation cannot multiply the number
of MAIN choices by the number of possible returns or nobles.

[Proofs, enumeration and reachable witnesses](candidate-count-proofs.md).
