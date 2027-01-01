# Guess round: fewer stops for missing experts in a browser (first thing after 5.8.88)

For Qwen4 35B-A3B UD-Q4_K_XL in BrainSpawn's page: 13 stops a token in the first answer, 10 in the second, 16 to 20 ms each; a token without a stop takes about 45 ms (one line through Lore's four rows of 12-29, `qwen4-browser-2026-12-23.md`).
State: a design from reading the code. Nothing here is built or measured, except where it says so.

## Today

`WebGPUDecodeCapture.ReplayStepAsync` starts the whole recorded step. `ExpertRouter` writes on the card what each block chose; the first block with a missing expert puts its number into word 0, and every later dispatch does nothing (`WebGPUStoppablePlan`). The host reads the choices (`ExpertRouting.SettleAsync`), brings the
experts of that ONE block, and the step goes on from that block's router. One question to the card, one read and one upload for each stop.

## The round

1. **Save the states** of the recurrent blocks (`RecurrentStateCache.Save`, in buffers that are kept). K/V rows need nothing: they are addressed by position and are written again.
2. **Run the whole step without stopping.** A missing expert is left out: its weight in the plan is 0, the choice is written down as always. (12-23, counted on CUDA: 88 % of what later blocks name is right then; with another expert in its place 3 %.)
3. Nothing was missing: the step is done, at the price of step 1.
4. Else b = the first block that missed one. Its own choice is right; what the blocks behind it chose is a guess. **Bring all of them at once**, b's and the guessed ones.
5. **Put back the states of the blocks behind b**, and run from b's router on as today, with stops. What was computed without an expert never reaches an answer: the tokens must be the same bit for bit as without the round. That is the test.

## In the code

- **The switch between "stop" and "go on":** one more int behind the table of places, so no kernel gets another binding (WebGPU has eight). In "go on" the router does not write word 0 and sets the weight of a missing expert to 0. The host finds b itself: it has the choices and knows who is on the card.
- **States:** restore only the blocks behind b. Block b's own state was updated before its router ran and is right.
- **Counting:** `SettleAsync` tells the store what was used, once a token. A guess must not count as a use. But an expert that is on the card and guessed must not be pushed out by the ones that are brought: the store needs a call "bring these, keep those", next to `EnsureResidentAsync`.
- **When:** only when a stop is likely, by the misses of the last tokens. With 2 stops a token (Q2's second answers) the round may cost more than it saves: measure where the line is.
- **Several reads at once** from the file, and uploads while the others are still read. Today each stop waits for its reads.

## A prompt

A question of 48 tokens lacks about 1,700 experts with Q4: 3.5 GB, 8 s to the first word in the page. The number stays the same with a round, but the reads of all blocks can overlap. For a prompt the pool has to hold what the whole step needs (3,295 places for 1,700: it does; a longer prompt goes in pieces). First measure how the 8 s divide: reading, uploading, stops, computing.

Measured since (Lore, 12-29, NV1080, ML 5.8.88, Qwen4 in the page): the time hardly depends on the number of tokens. Q4: 27 new tokens 6.8 to 7.4 s, 48 tokens 7.9 to 8.1 s; Q2: 2.7 and 4.5 s. A first picture or a menu lacks about 9,000 experts:
31 to 50 s after the picture itself was read (8 to 10 s). Lore's guess, not checked: what each block lacks is brought once a block, for all tokens together. That fits, and it is where overlapping reads of all blocks help most.

## The order

1. Count again with Lore's conditions (3,295 places) from the recorded answers: stops a token before and after. If it stays above 5, think again.
2. The switch in the router and the saved states, with a test on a tiny mixture of experts with too small a pool: same bits as without, on WebGPU.
3. "Bring these, keep those", several reads at once.
4. Times on Yoda with Qwen4's file from Lore, or by Lore with a local package. Then the prompt.

Expected (calculated): Q4's second answer 202 ms a token -> 110 to 145.
