# 480,000 Simulated Games of a 1v1 Catan Alternative: What a Superhuman Bot Learned, and Why 4-Player Is Still Hard

Most people who play hex-island resource-trading board games have never heard of 1v1, and the version almost everyone cares about is 4-player. Yet in the last year, 1v1 crossed into comfortably superhuman AI play, while 4-player remains an open problem where bots still lag top humans and large-scale strategy data is much thinner.

This repository packages the **10,000-board 1v1 dataset** (`data/boards_10000.csv` and `data/boardBalanceStudy.json`), the five main charts, and a concise summary of why 1v1 fell first, what 480,000+ simulated games taught us, and why adding two more seats and a trade button breaks the standard AlphaZero playbook.

---

## Why 1v1 Fell First

We build [TwoSheep.io](https://twosheep.io), a free, ad-free browser alternative to Catan. Most casual play is 4-player (or larger tables, up to 12 players), where table politics and live negotiation decide half the game.

Competitive online 1v1 is a different animal. Two players race to 15 victory points on the standard 19-hex board with a 9-card discard limit, friendly robber, balanced dice, a four-pick snake draft (red picks 1 and 4, blue picks 2 and 3), and **no player-to-player trading** (bank and harbor trades only).

Strip out player trading and drop the table to two seats, and the math changes overnight. You get a strict two-player, zero-sum stochastic game, closer to backgammon meets chess than a diplomacy game. Neural networks paired with real-time search thrive in that regime. **HexN** published the first superhuman 1v1 claim; our own sub-second CPU-only bot, **Dall Jax**, is currently **722–186** (~79.5%) against humans on the [TwoSheep 1v1 Bot Ladder](https://twosheep.io/bot-ladder) and also plays live on the open [OpenHex 1v1 leaderboard](https://openhex.io/leaderboard/1v1) as `2s-Dall-Jax`.

Having a superhuman 1v1 engine finally lets you treat hex-board strategy like an empirical question instead of table folklore. We had Dall Jax draft 10,000 random Ranked 1v1 boards (seeds 1 to 10,000) for both sides and play every draft out 48 times (**480,000 games**), plus **10,000 full-strength self-play games** (185,163 development cards drawn and 146,074 bank trades) and **60,000 controlled counterfactual drafts** where we changed one variable at a time.

Every percentage "point" below is a percentage point of win chance (moving from 50% to 55% is +5 points). Every rule was discovered on the odd-numbered boards and checked on the even-numbered ones.

---

## 1. Going First Barely Matters on Average (53.0%), Yet 39% of Boards Are Lopsided Before Turn 1

Across all 10,000 boards, the first player won **53.0%** (±0.3) of games, and the second player was favored on **41%** of boards.

That calm average hides a massive spread. On **39% of random boards**, one seat starts more than 10 points ahead of even before the first roll. The full range ran from **19.2%** for the first player (board #1654, where player 1 won 10 of 48 games) up to **90.1%** (board #4305, 45 of 48 games).

![Win-rate spread across 10,000 random 1v1 boards split by gap to second-best opening pick, beside Board #4305](charts/split-gap.png)

*Left: win-rate spread across all 10,000 random boards (blue favors second player, red favors first), split by how far the top opening spot leads the second-best spot. Right: Board #4305, where one clear #1 spot gave player 1 45 of 48 wins.*

**The twist: you cannot spot a lopsided board with normal board heuristics.** Total pips, 6s and 8s, ore abundance, and desert placement moved group averages by 3 points at most and explained roughly **0%** of out-of-sample variance. Even the common guess that second-player boards lack ore failed (boards under 35% for player 1 averaged 9.8 ore pips vs. 9.7 overall).

What *does* separate lopsided boards (explaining 16% of variance by itself) is **whether one opening spot stands alone**:

- When the #1 first pick leads #2 by under 2 points (1,905 boards), player 1 wins **47.5%**.
- When #1 leads #2 by 10+ points (3,075 boards), player 1 wins **59.4%** (and **62.8%** when the gap is 15+ points).
- Count spots within 3 points of the best: with 1 standout spot, player 1 wins **54.9%**; with 2 near-equal spots, **49.3%**; with 3, **44.8%**; with 4 or more, **41.6%**.

In a snake draft, ties hand the second player two elite spots back-to-back.

*Methodology note:* Our first draft of this study reported 61.4% for the first player. That turned out to be a bug in our fast rollout check, which played picks 2 through 4 too weakly and inflated going first by 8 points. Fixing the draft search and re-running all 480,000 games brought the true average down to 53.0%. (In a 10,000-game full-strength check with search on every move, one game per board, player 1 won 54.45% ±0.98.)

---

## 2. Resource Variety Crushes Pip Counting (and Pick 3 Is the Hardest Pick)

Take two settlements with the exact same **18 pips** between them:

- Covering **3 resources**: **43%** win rate.
- Covering **4 resources**: **59%** win rate.
- Covering **all 5 resources**: **74%** win rate.

![Win rate by total pips on the two opening settlements for three, four, and five resources](charts/variety.png)

*At every total pip count, adding a missing resource is worth roughly 3 extra pips.*

Because strong drafts only sacrifice variety for something big in return, we also dealt 60,000 random settlements (good and bad) and played them out. Holding everything else equal, **one extra resource type was worth +15.8 points**, compared to **+5.4 points per extra pip**. Missing **brick (-18.7)** or **wheat (-18.4)** hurt far more than missing **wood (-16.2)**, **ore (-13.0)**, or **sheep (-11.2)**. Resource pairs carried a bonus too: ore paired with wheat added +3.2 points, and wood paired with brick added +3.4. Spreading across more distinct dice numbers did nothing measurable (-0.3), while doubling the same 6 or 8 cost 3.2 points.

As a result, **blindly taking the highest-pip spot is one of the biggest opening mistakes in 1v1.** Dall Jax passes over the highest-pip intersection on **52% of boards at Pick 1** and **59% to 66% at Picks 2 through 4**. We replayed those boards forcing the highest-pip pick or Dall Jax's own second choice under identical dice:

| Opening Pick | Cost of 2nd-Best Spot (win pts) | Cost of Highest-Pip Spot When Skipped (win pts) |
| --- | ---: | ---: |
| **Pick 1** (Player 1) | -9.4 | -17.3 |
| **Pick 2** (Player 2) | -2.5 | -5.1 |
| **Pick 3** (Player 2) | -10.7 | -20.6 |
| **Pick 4** (Player 1) | -4.8 | -14.4 |

Pick 2 is forgiving because you pick again immediately; **Pick 3 is the knife-edge pick** that locks in your pair.

One subtler Pick 2/3 finding: because Player 2 places two settlements in a row, it is easy to assume the order does not matter. It does, because your starting cards come from the settlement placed **second**. Keeping the exact same two spots, roads, and opponent reply while swapping only the placement order cost **5.0 points** (±0.4), purely from the starting hand.

---

## 3. Starting on a Harbor Is an 18–32 Point Trap, and 3:1 Beats Almost Every 2:1

On paper, a 3:1 harbor is worth +11.0 points against an inland spot with the same pips. In practice, a coastal spot touches at most two hexes instead of three, so you bleed pips and variety.

Dall Jax started on a harbor on just **7 of 10,000 boards (0.07%)**, and at most 3.4% even on Pick 4. Forcing one opening pick onto the best harbor on the board cost **18 to 32 points** (30 at Pick 1, 18 at Pick 2, 32 at Pick 3, 26 at Pick 4).

Yet **79% of players finished the game with a harbor**, typically building out to one around turn 25. Once you expand to a harbor, which one should you want? Across 146,074 bank trades and 2,718 evaluated positions, **the generic 3:1 harbor beat every single 2:1 harbor on average.** A specialized 2:1 harbor only beat 3:1 once you held **15 or more pips** (cities counting double) of wood (+2.3), brick (+0.6), or sheep (+0.5). **Wheat and ore 2:1 harbors still lost to a 3:1 even at 15+ pips**, because in 1v1 you are almost always trading *for* ore and wheat (71% of what Dall Jax takes in midgame bank trades), rarely dumping them.

And on bank trades themselves: half of Dall Jax's trades are 4:1 (3.7 per game out of 7.3 total), and **86% of all its trades spend the card that exact same turn** (45% dev card, 19% settlement, 14% city, 8% road).

---

## 4. Development Card Myths Tested Across 185,163 Draws

Because which development card you draw is random, 10,000 full-strength games give a clean natural experiment across 92,596 open-game draws (where both sides still had at least 15% win chance):

![Change in win chance by development card drawn across four game phases](charts/worth.png)

*Change in win chance relative to the average development card drawn in the same position, grouped by the leading player's visible victory points.*

Five things stood out:

- **Monopoly is never a bad draw.** It stays above average from early game (+13) through endgame (+5), and works even when the opponent holds **2 cards or fewer** (+9 ±3), because you can wait: Dall Jax plays only 38% of its Monopolies immediately.
- **Early Victory Point cards are the worst draw in the deck (-10 to -11 points).** They do not even reach average until you have roughly 11 VP of your own (hidden points included).
- **Late Road Building is a -4 to -7 point brick**, and being two roads away from Longest Road did not rescue it (-2, within noise).
- **Build your first two cities before buying two dev cards.** Dall Jax prefers the first city over two dev cards in **99% of positions (+8 points)** and the second city in **77% (+3 points)** before the midgame lead fades.
- **Robber knight discipline:** When the robber blocks only your opponent's hexes, Dall Jax rolls first **94% of the time** and keeps its knight all turn 88% of the time. Even when playing the knight would claim Largest Army, it still holds it before rolling **89% of the time**.

---

## 5. Why Humans Accuse the Bot of Cheating: Balanced-Dice Card Counting

Play Dall Jax on the Bot Ladder and you will see eerie moves: it ignores your city on an 8, moves the robber onto an 11, and an 11 rolls two turns later.

Checking **35,628 real rolls** across 556 human-vs-Dall games shows the dice are completely fair (Dall rolled 7s on 15.5% of rolls vs. 15.3% expected; humans rolled 15.3% vs. 15.5% expected). What Dall Jax actually uses is **public deck math**.

Online 1v1 uses balanced dice (a 36-card deck matching two-dice frequencies, reshuffled when fewer than 13 cards remain every 24 rolls, with recent-5-roll repeat markdowns and 7-equalizing weights between players). Everything in the formula is public history. Late in a deck, all five 8s can already be gone (0% until shuffle) while 11 sits at 14.5%, nearly triple plain dice.

![Roll 44 of a real game: plain dice say block the 8 at 13.9%, balanced deck says 8 is 0% and 11 is 14.5%](charts/robber-11.png)

*Roll 44 of a real game against a human (16 cards left in the 36-card deck): plain dice say block the 8; the deck says 8 is dead at 0% and 11 is 14.5%.*

In 242 real games where we ran Dall Jax's intuition twice (with true deck history vs. told dice were plain), only **1 decision in 27** changed, but **robber placements changed 1 time in 8**. When we pitted deck-aware intuition against plain-dice intuition across 6,780 games, knowing the deck was worth roughly **53% vs. 50%**. Card counting gives a real edge, and creates the moves that feel psychic, but strategy accounts for almost all of Dall Jax's ~80% win rate against humans.

---

## Now the Real Question: Why 4-Player Is Still Hard

None of the numbers above carry over blindly to 4-player play. Going first, harbor timing, Monopoly value, and resource scarcity all warp once three opponents can trade around you or gang up on the leader.

And to be completely transparent: **we do not have a pro-crushing 4-player bot yet**, and nobody else has proven one either. You cannot just point the AlphaGo/AlphaZero template at a 4-player trading board and wait for a world champion, because four core assumptions break at once:

![Four ways 4-player hex boards break classic AlphaZero: table politics, dice and events, hidden hands, and live trading](charts/alphazero-vs-4p.png)

1. **No zero-sum minimax.** Blocking or robbing the apparent leader often hands the game to second place. Worse, self-play against identical clones tends to converge to brittle "clone-only" conventions that look solid in an echo chamber and fall apart when three humans balance the table late in the game.
2. **Live free-form negotiation.** Trading is half of 4-player play (and expands to three extra commodities plus knight politics in Cities & Knights). Deciding when to propose, counter, accept, or freeze out a leader is a huge non-cooperative action space that depends on human psychology, not just raw expected value.
3. **Hidden information across three independent hands.** Face-down victory points, unplayed knights or progress cards, and robber steals mean public victory points are a notoriously poor proxy for who is actually about to win on the next turn.
4. **Stochastic branching explosion.** Before the dice even come back to your seat, three opponents roll, discard on 7s, steal, buy hidden cards, and run multi-party trades.

Our strongest 4-player neural-network bots today (**Damara Jax** for 4-player Base, winning 31%+ solo against three of our prior top bots where an even seat wins 25%, and **Racka Jax** for 4-player Cities & Knights, beating rule-based C&K bots over 95% of the time) run CPU-only in under a second per move and already give strong club players a real fight. Both `2s-Dall-Jax` (1v1) and `2s-Damara-Jax` (4-player) are live on the public [OpenHex bot ladder](https://openhex.io/leaderboard/4p) so anyone building hex-game AI can benchmark against the exact shipping engines.

Closing the remaining gap from strong 4-player bots to top human 4-player tournament champions is the interesting part still ahead.

---

## Dataset Files & Schema

This repository contains the complete 10,000-board study data (`seeds 1..10000` of TwoSheep's standard 19-hex Ranked 1v1 board generator, 480,000 rollouts):

- **`data/boards_10000.csv`** (flat table, 10,000 rows): ready for pandas, DuckDB, R, or Excel.
- **`data/boardBalanceStudy.json`** (1.8 MB): full columnar v2 study file including `vertexXYZ` cube coordinates for all 54 vertices, top-6 scored opening spots per board, precomputed feature splits, and regression summaries.

### `data/boards_10000.csv` Columns

| Column | Description |
| --- | --- |
| `seed` | Board generator seed (`1` to `10000`). |
| `played_p1_win_pct` | Player 1 win chance (%) combining the 48 played games with Dall Jax's post-draft evaluation (shrinkage reduces 48-game binomial noise). |
| `estimate_p1_win_pct` | Dall Jax's pre-draft Player 1 win estimate (%) before any settlement is placed. |
| `p1_wins_of_48` | Raw count of wins by Player 1 out of 48 rollouts on this board. |
| `gap_to_second_pick_pts` | Win-chance gap (percentage points) between the #1 and #2 first picks by Dall Jax's pre-draft estimate. |
| `pick1_resources` | Resources touched by Dall Jax's first settlement (e.g. `brick+ore+wheat`). |
| `pick1_vertex` .. `pick4_road_to` | Vertex index (`0..53`, matching `vertexXYZ` in the JSON) and road target vertex for all four snake-draft picks (red picks 1 and 4; blue picks 2 and 3). |
| `desertRing`, `pips_*`, `topVertexPips`, `vertices12plus`, `nearBest`, `redsOneResource`, `desertNeighbourPips`, `matchedHarborPips`, `greedyStandout`, `greedySnake`, `pick1IsTopPips` | 15 board-level and opening features computed for each seed. |

### Quickstart (Python / pandas)

```python
import pandas as pd

df = pd.read_csv("data/boards_10000.csv")
print("Mean P1 win % (played):", df["played_p1_win_pct"].mean().round(2))     # 52.99
print("Mean P1 win % (pre-draft):", df["estimate_p1_win_pct"].mean().round(2)) # 53.64
print("Pick 1 skips highest-pip spot:", (df["pick1IsTopPips"] == 0).mean().round(3)) # 0.524
# Note: played_p1_win_pct applies empirical-Bayes shrinkage toward the post-draft estimate
# (34.1% of shrunk board values are >10 pts from 50%; the noise-adjusted true tail share in
# boardBalanceStudy.json -> scores.played.summary is 39%).
print(df.nlargest(5, "played_p1_win_pct")[["seed", "played_p1_win_pct", "p1_wins_of_48", "gap_to_second_pick_pts"]])
```

---

## Explore the Data and Try the Bots

- **Interactive 10,000-board 1v1 explorer** (inspect every board visually with histograms, splits, and spot evaluations): [twosheep.io/learn/board-balance](https://twosheep.io/learn/board-balance)
- **Full 4-part 1v1 series**: [Board Balance](https://twosheep.io/blog/1v1-board-balance-study) · [Openings](https://twosheep.io/blog/1v1-opening-study) · [Dev Cards](https://twosheep.io/blog/1v1-dev-card-study) · [Trades & Harbors](https://twosheep.io/blog/1v1-trade-and-harbor-study) · [Is Dall Cheating? (Balanced Dice)](https://twosheep.io/blog/is-dall-cheating)
- **Challenge Dall Jax (1v1), Damara Jax (4P), or Racka Jax (4P C&K)** or review your own games with free Ultra reviews (within a daily limit) and 3,000+ setup puzzles: [twosheep.io/jax](https://twosheep.io/jax)
- **Benchmark your own bot against ours** on the open-source ladder: [openhex.io](https://openhex.io)

## License

This dataset, writeup, and charts are released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE). You are free to share, analyze, and adapt the data with attribution to TwoSheep.io.

*(TwoSheep.io is a free, independent online alternative to Catan and is not affiliated with, sponsored by, or endorsed by Catan GmbH or Catan Studio.)*
