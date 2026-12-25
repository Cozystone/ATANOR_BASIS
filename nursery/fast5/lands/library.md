# What is already known: learning faster inside one life because the rooms share a hidden law
Library job, 12-25 12:27 to 12:49 (PC clock). Nothing was run on our nets. World in question: fast5/LANDS.md.

How each source was read
- [page] the page was opened through the reading tool, which hands back an extract made by a small model, not the raw text. Long pages: only the first 100,000 characters.
- [page x2] opened twice with different questions, same numbers both times.
- [search] only the summary of a search result. Do not quote as read.

## 1. What we already had (not new)
Own measurements
- 12-24 15:32: 22 lived brains reach the line in a new room in 20,000 lives (median), newborns in 133,000 to 164,000: 7 times. Number of rooms lived (1, 6, 8, 16) does not matter. This is learning by weights.
- solo: many-room brains against one-room brains, median ratio 1.0. More living does not speed learning by weights.
- 12-24 19:10: twelve rooms of one kind in one unbroken life, unreared memory: flat (.74 .74 .74 .73, ceiling .94). With nights that choose among sheets .68 to .84 (ceiling .87).
- 12-24 23:18: judged infants, last three rooms against the first three: +.081 +.066 +.111 +.059. They had been reared on lives of ONE room.
- I found no run in our notes that reared a net by whole-life learning on lives of many rooms in one land (E31 read in part, not whole).
Papers already in our notes: Harlow 1949, Wang 2016 / 2018, RL2, Goudar 2023, Kirsch 2022, Raventos 2023, Chan 2022, Nguyen & Reddy 2024, Wang 2025 (10,000 tasks), XLand 2021, AdA 2023, XLand-MiniGrid, Banyan 2026, Alchemy 2021 (end scores and the repair), Tse 2007, Behrens 2018, Zhou 2021, Samborska 2022 and El-Gaby 2024 (one line each, no numbers of tasks), TEM 2020, Van de Maele 2026, Kemp 2007 (named only), Cacioli 2026, First-Explore, ReLIC, VariBAD (named), chrono start of gates, lifetime return (Zheng 2020).
Not in our notes before today: Lange & Sprekeler, E-RL2, LaMer, Kumar 2021, Schug 2024, Genewein 2023, DynaMITE-RL, HyperX, RL3, Coda-Forno 2023, Feinman & Lake 2018, Goodman 2011, Baram 2021, "From sequences to schemas" 2026, Lee 2026.

## 2. Findings
1. Alchemy (2021), https://arxiv.org/abs/2102.02926 [page x2]. Closest twin of our lands: a hidden law stays for 10 trials of 20 steps, the things change every trial. Agents 140.2 +- 1.5 and 156.2 +- 1.6, random helper 145.7 +- 1.5, perfect reasoner 284.4 +- 1.6. The perfect reasoner used fewer potions in the last trial than in the first; the agents did not change. Repair (symbolic form): also predict counts of features that are in view; score near the perfect reasoner, and the change across trials appeared. Credit .99 a step.
2. Genewein 2023, https://arxiv.org/abs/2302.03067 [page x2]. Streams whose hidden rate changes at unmarked moments, 256 long. RNN and LSTM of 256 units, trained to predict the next symbol, came near the exact Bayes reasoner; plain RNN a little worse; LSTM best on streams longer than trained. 10 starts. No law above the changes was tested.
3. DynaMITE-RL 2024, https://arxiv.org/abs/2402.15957 [page x2]. Hidden state changes at unmarked moments in one life. RL2 33.4 +- 1.6 against 42.9 +- .5 (grid), -150.6 +- 1.2 against -8.4 +- 5.1 (reacher). 5 seeds, credit .99. Cure: one belief per session, a learned guess of the session's end, learning a belief only from its own session. The authors leave layered hidden states (our case) to later work.
4. Lange & Sprekeler 2022, https://arxiv.org/abs/2010.04466 [page x2]. Life length and spread between lives decide whether a net learns in life or keeps a fixed habit. Near the edge 1,000 nets split in two: a peak that never tries, a broad tail that does. Tested at another life length, shorter or longer, they do worse. 48 units, 30,000 episodes, credit raised .4 to .999.
5. E-RL2 (2018), https://arxiv.org/abs/1803.01118 [page] and LaMer (ICLR 2026), https://arxiv.org/abs/2512.16848 [page x2]. E-RL2: the trying episodes are not paid; best end score in Krazy World, widest spread early (figures only, no table). LaMer, language agents, 3 episodes: Sokoban 42.4 52.0 55.9 against 41.6 43.6 44.1; MineSweeper 44.1 66.4 74.4 against 52.0 54.9 55.1; Webshop 67.8 84.4 89.1 against 73.4 74.6 75.2. Best weight across episodes .6 in two worlds, .9 in one.
   Also HyperX 2021, https://arxiv.org/abs/2010.01062 [page]: where pay is rare every plain method fails (RL2 -.7, VariBAD -1.1, with pay for novelty 819.6).
6. How far a recurrent net reaches. Wang 2016, https://arxiv.org/abs/1611.05763 [page x2]: 48-unit LSTM, lives of 150 trials, credit .8. Kumar 2021: credit .9. Ni 2023, https://arxiv.org/abs/2307.03864 [page]: LSTM falters when it must recall over 250 steps; when an act pays only 250 steps later LSTM and transformer both fail.
   Also RL3 (2025), https://arxiv.org/abs/2306.15909 [page]: RL2 (transformer) gets worse with longer lives; handing it running estimates of worth helps.
7. Kumar 2021, https://arxiv.org/abs/2010.02317 [page x2]. Separate nets reared on each world. Lawful boards against boards with matched statistics and no law. People better on lawful, LSTM (120 units, a million episodes, credit .9) better on lawless, both p < .0001. 25 people a world, 24 boards each.
8. Schug 2024, https://arxiv.org/abs/2312.15001 [page x2]. New mixtures of known pieces. 8 pieces, up to 2 at a time, met against unmet mixtures: multiplying nets 96.95 to 96.05 % and 90.06 to 87.45 %; lump nets 60.07 to 59.76 and 61.33 to 60.6 (poor on both, no extra loss on the new). Pieces met only one at a time: multiplying nets 95.72 to 26.91 %. More pieces at once than in training: 78 % at 4, 33 % at 8. Needed: every piece met, and the met mixtures hang together through shared pieces. Many spare modules hurt.
9. Feinman & Lake 2018, https://arxiv.org/abs/1802.02745 [page x2]. Net with 30 hidden units: the law "names go by shape" carried to new kinds from 4 kinds x 3 examples (.80) or 2 x 6 (.71). Pictures: 8 x 6 (.75), 32 x 3 (.74), 4 x 12 (.70). 10 nets a cell. By weights, not by state. Goodman 2011, https://doi.org/10.1037/a0021336 [abstract]: a perfect reasoner often holds the abstract law before the single cases.
10. Mice. El-Gaby 2024, https://doi.org/10.1038/s41586-024-08145-x [page]: 13 mice, up to 40 tasks. First-try inference absent in early tasks (p .168), present in late ones (p .004). Gain over the first 20 trials faster in tasks 36-40 than in 1-5 (trial x task p .030). First ten tasks about 335 trials each, later 35. Samborska 2022, https://doi.org/10.1038/s41593-022-01149-8 [page]: 9 mice, 10 problems x 10 reversals, fewer trials a reversal over problems F(9,72) = 3.91 and within a problem 3.52; afterwards flat (p .09).
    Baram 2021, https://doi.org/10.1016/j.neuron.2020.11.024 [page]: 28 people were taught the structure for four days first. It shows use of a known structure on new pictures, not faster learning.
11. Coda-Forno 2023, https://arxiv.org/abs/2305.12907 [page]. GPT-3, weights still, 5 tasks in a row. Bandit regret falls by task -.031 +- .012 and by trial -.221 +- .012. No shuffled and no lawless control.
12. 2026, small recurrent nets. "From sequences to schemas", https://www.biorxiv.org/content/10.64898/2026.04.10.717706v1.full [page]: 160-unit RNN that had to name the type of a sequence built a compact code (rank 3) and then learnt prediction faster and carried it further; copying as a first task only sped memorising; frozen weights gave nothing. No size of the gain in the text. Lee 2026 (Uchida lab) [search]: with repeated reversals, mice and RNNs move from learning by weights to learning in the running state.
    In about ten searches aimed at it I found no 2025-26 paper with a small recurrent net, weights still, that learns each new room faster because of a law lasting its whole life with unmarked doors.

## 3. Sums made here
- Lived kinds (12): each of the 8 pieces is lived in 4 to 6 kinds; all 21 pairs are lived, 6 of them in one kind only, 15 in two; all kinds hang together through shared pieces. Each held-out kind has 5 lived neighbours that differ in one piece. So the condition of finding 8 holds.
- Gamma works by the second in fast4 (learn.cu: gamma to the power of the time gone by). Knowing the land saves about 1.3 wrong acts a room (2.5 to 1.2). Weighted by gamma, seen from the end of room 1, that is worth: gamma .95: 2.0 rooms, at most 2.6 wrong looks; .97: 3.5 rooms, 4.6 looks; .99: 8.4 rooms, 10.9 looks. Inference: with learning through the whole life, gamma cuts the credit for what to TRY, not for what to REMEMBER.
- If a share of .26 of births finds it (Wang 2016, single LSTM), four births all miss with chance .30, eight with .09. With .43: .11 and .01.

## 4. Could not check
- Curves over trials in Alchemy, Wang 2016, E-RL2 are figures; no numbers in the text.
- Lee 2026: the lab page refused the reader (403), not opened. Kemp 2007 original not opened.
- PMC showed a browser check for Samborska; read through the open Europe PMC service instead.
- Whether the 250-step limit of LSTMs holds for our gates, which work by the second: not known.

## 5. First
1. Rear on the exam's own life (128 s, 16 rooms, one look a second), and rear a twin in the lawless land. Read W(k) and F(k) room by room, by kind of land, against the perfect reasoner and the door-wiped twin. At least eight births; count those that find it.
2. If W stays flat: first check whether it drags the old room through the door, then add the side goal of predicting its own next senses and pay. Before more kinds, longer lives or a bigger net.
3. Leave gamma, pay for trying and quick looks (.25 s = 512 looks a life) alone until a far-seeing reasoner has been priced against the greedy one.
