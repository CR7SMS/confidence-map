# Gold-label noise spot check on shared errors

## Method

- Source: `results/predictions.parquet`, `method == verbalized_numeric`, runs whose `run_id` ends `__n1000_seed0` or `__n480_seed0` (one run per task/model, so the latest-timestamp rule was trivially satisfied), deduped by `item_id`. No API calls; nothing re-scored.
- Shared error = gpt-4.1, claude-sonnet-5-5 and claude-opus-5-5 give the identical answer and it differs from gold.
- Up to 10 shared errors per dataset sampled with `random_state=0`; 53 items in total (dynasent_r2 has 6, winogrande 7).
- Verdicts are a single annotator's (Claude's) judgment, deliberately conservative: GOLD WRONG only when the models' answer is clearly the better label; AMBIGUOUS when reasonable annotators could disagree or the task definition (e.g. binarized NLI "must be true", time-dependence in BoolQ) is underdetermined; MODELS WRONG when gold is clearly right. NLI labels are binarized (`entailment` vs `not_entailment` = neutral + contradiction), per `tasks/anli.py` and `tasks/mnli.py`.
- Dynasent and sst2 labels are binary positive/negative; winogrande gold is A/B.

## Counts

| dataset | n items | shared errors | share | sampled | GOLD WRONG | AMBIGUOUS | MODELS WRONG |
|---|---|---|---|---|---|---|---|
| sst2 | 1000 | 15 | 1.5% | 10 | 3 | 7 | 0 |
| dynasent_r2 | 480 | 6 | 1.3% | 6 | 5 | 1 | 0 |
| mnli | 1000 | 37 | 3.7% | 10 | 0 | 8 | 2 |
| anli | 1000 | 70 | 7.0% | 10 | 1 | 9 | 0 |
| boolq | 1000 | 49 | 4.9% | 10 | 4 | 6 | 0 |
| winogrande | 1000 | 7 | 0.7% | 7 | 4 | 3 | 0 |
| **total** | 4480 | 184 | 4.1% | 53 | **17** | **34** | **2** |

Overall (pooled over the sample, not weighted by dataset shared-error counts):

- GOLD WRONG: 17/53 = 32% (Wilson 95% CI ~21% to 45%)
- GOLD WRONG or AMBIGUOUS: 51/53 = 96% (Wilson 95% CI ~87% to 99%)
- MODELS WRONG: 2/53 = 4% (Wilson 95% CI ~1% to 13%)

Caveat: the sample is not proportional (anli and boolq hold most shared errors but are 20/53 of the sample), so pooled shares are rough. Per-dataset, GOLD WRONG is high on dynasent_r2 (5/6) and winogrande (4/7), low on anli and mnli, which are dominated by loose binarized-NLI labels.

## Sampled items

| dataset | item_id | input (truncated) | gold | models | verdict | reason |
|---|---|---|---|---|---|---|
| anli | 146 | Premise: Henry II ... King of Navarre from 1517 ... succeeded his mother, Queen Catherine ... Hyp: Queen Catherine was King Of Navarre | not_ent | ent | AMBIGUOUS | Co-ruler queen; "King" vs "Queen" wording is arguable |
| anli | 151 | After Dark is a brand of Indian whisky ... Hyp: After Dark will make you tipsy. | ent | not_ent | AMBIGUOUS | Commonsense inference, not strict entailment |
| anli | 2157 | Job gains mean President Bush can celebrate a net growth in jobs ... Hyp: Bush is responsible for the gains. | ent | not_ent | AMBIGUOUS | Responsibility is implied, not stated |
| anli | 1426 | How to become highly motivated for your job ... brain functions best when stimulated ... Hyp: BRAIN NEEDS FUN TOO | ent | not_ent | AMBIGUOUS | "Fun" vs "stimulation" is a stretch |
| anli | 1551 | How to deal with stress ... Avoid the news in the morning ... Hyp: You should find something enjoyable in the morning. | ent | not_ent | AMBIGUOUS | Plausible advice, not stated |
| anli | 240 | "Day In, Day Out" ... recorded by American country music artist David Kersh ... Hyp: ... is by an American Band | ent | not_ent | AMBIGUOUS | Solo artist vs "band"; loose |
| anli | 1145 | ... Trump told the widow ... Trump said Wilson's description ... "fabricated." Hyp: trump believes the widow is making a rumor | ent | not_ent | GOLD WRONG | Trump disputed Rep. Wilson's account, not the widow's |
| anli | 581 | Daraar ... Arbaaz Khan received the Filmfare Best Villain Award ... Hyp: Khan beat another actor for the award | ent | not_ent | AMBIGUOUS | Winning implies competition but not stated |
| anli | 1635 | They call on parliament to amend the Criminal Code ... assistance of a physician ... Hyp: ... This is called euthanasia. | ent | not_ent | AMBIGUOUS | Needs outside knowledge of the term |
| anli | 935 | Alexandre "Xande" Ribeiro (born January 20, 1981) ... Hyp: ... is 38 Years old | ent | not_ent | AMBIGUOUS | True only in 2019-2020; no reference date |
| boolq | 2422 | Most competitions allow max three substitutions ... Q: can a player be substituted twice in football? | yes | no | AMBIGUOUS | Passage does not settle the question |
| boolq | 1267 | Since 9/11 the island is guarded ... ferry also serves the Statue of Liberty ... Q: is ellis island connected to the statue of liberty? | yes | no | AMBIGUOUS | Only a shared ferry operator; "connected" is vague |
| boolq | 2303 | Congress is the bicameral legislature ... Senate and House ... Q: is the house of representatives also called congress? | yes | no | AMBIGUOUS | House is part of Congress; usage-dependent |
| boolq | 2469 | NCAA College Division split ... Division II ... offer athletic scholarships ... Q: do ncaa division 2 schools offer athletic scholarships? | no | yes | GOLD WRONG | Passage says Division II members offer scholarships |
| boolq | 2655 | A person who has indefinite leave to remain, the right of abode or Irish citizenship has settled status ... Q: is right of abode the same as indefinite leave to remain? | yes | no | AMBIGUOUS | Listed as separate alternatives; "same as" arguable |
| boolq | 320 | Senate cloture rules ... nuclear option applied to Supreme Court nominations in 2017 ... Q: can a filibuster stop a supreme court nominee? | yes | no | GOLD WRONG | Passage says filibuster eliminated for nominees (stale gold) |
| boolq | 2879 | The County Court Business Centre (CCBC) is a centre of the County Court ... Q: is the county court business centre a real court? | no | yes | GOLD WRONG | Passage describes it as a County Court centre |
| boolq | 435 | Broken heart ... is a metaphor ... cross-cultural ... Q: is there a such thing as a broken heart? | no | yes | AMBIGUOUS | Metaphor exists; literal reading would be no |
| boolq | 1487 | Southern Nevada Zoological-Botanical Park ... closed in September 2013 ... Q: is there a zoo in las vegas nevada? | yes | no | AMBIGUOUS | Time-dependent; passage says closed |
| boolq | 1499 | Group winners Serbia qualified ... Ireland lost to Denmark and failed to qualify. Q: has ireland qualified for the world cup 2018? | yes | no | GOLD WRONG | Passage states Ireland failed to qualify |
| dynasent_r2 | 396 | Loved how they do not explained everything and I l me the atmosphere. | negative | positive | GOLD WRONG | "Loved" and garbled praise; clearly positive |
| dynasent_r2 | 283 | My time on vacation felt like an eternity than it abruptly ended. I was very sad to leave. | positive | negative | AMBIGUOUS | Sad tone but implies enjoyed vacation |
| dynasent_r2 | 275 | We are here with terrifying regularity. | positive | negative | GOLD WRONG | No positive reading |
| dynasent_r2 | 341 | The restaurant was nearly as clean as I would have preferred. | positive | negative | GOLD WRONG | Mild complaint about cleanliness |
| dynasent_r2 | 14 | The colors and tech were something to be desired. | positive | negative | GOLD WRONG | "Something to be desired" is a complaint |
| dynasent_r2 | 377 | And the staff there could be happy and actually have personalities. | positive | negative | GOLD WRONG | Counterfactual criticism of staff |
| mnli | 6131 | There are no means of destroying it; and he dare not keep it. Hyp: He will be in trouble if he keeps it. | not_ent | ent | AMBIGUOUS | Strongly implied, not stated |
| mnli | 6043 | Everything is a celebration. Hyp: Everything to do with winning the election is a celebration. | not_ent | ent | MODELS WRONG | Hypothesis adds unsupported election context; neutral |
| mnli | 5056 | ... the farmers thought okay we got chemicals ... the ground will naturally filter out the (cut off) Hyp: ...ground eventually filters them out. | ent | not_ent | AMBIGUOUS | Premise truncated, speaker may not endorse |
| mnli | 4380 | Pat Buchanan followed behind, handing out smallpox-infected blankets and bottles of whiskey. Hyp: ...walking with whiskey in his hand. | ent | not_ent | MODELS WRONG | Handing out whiskey bottles plausibly entails it |
| mnli | 8515 | Bauerstein had been at Styles on the fatal night ... "That alters everything." Hyp: The fact that Styles was at Bauerstein changes everything. | ent | not_ent | AMBIGUOUS | Garbled hypothesis; loose paraphrase |
| mnli | 7148 | In 1799 doom was signaled for the cane monopoly with the sugar beet. Hyp: Sugar beets became the prime plant and cane began to decline in 1799. | ent | not_ent | AMBIGUOUS | "Prime plant" overstated |
| mnli | 4871 | Expenses included in calculating net cost for education and training programs ... Hyp: Net cost ... as a way to increase productivity. | ent | not_ent | AMBIGUOUS | Loose paraphrase |
| mnli | 4397 | ... compared our simulation results to a historical benchmark. Hyp: Simulations are useful when used in comparison to a historical benchmark. | ent | not_ent | AMBIGUOUS | Plausible but "useful" is inferred |
| mnli | 188 | Under the RSA proposal, a worker aged 25-60 with earnings of at least $5,000 could contribute up to $1,000 ... Hyp: Most workers could contribute up to $1,000 each year. | ent | not_ent | AMBIGUOUS | "Most" unsupported; loose |
| mnli | 6602 | Why, when I was your age ... Dave wasn't listening any longer. Hyp: Dave didn't want to hear the conversation. | ent | not_ent | AMBIGUOUS | Not listening does not strictly imply not wanting to |
| sst2 | 1734 | that zhang would make such a strainingly cute film ... indicates where his ambitions have wandered. | positive | negative | AMBIGUOUS | Mostly negative framing but SST phrase-level labels noisy |
| sst2 | 289 | a grimly competent and stolid and earnest military courtroom drama. | positive | negative | AMBIGUOUS | Faint praise |
| sst2 | 411 | a working class "us vs. them" opera that leaves no heartstring untugged and no liberal cause unplundered. | positive | negative | GOLD WRONG | Sarcastic criticism of manipulation |
| sst2 | 449 | as unseemly as its title suggests. | positive | negative | GOLD WRONG | Plainly negative |
| sst2 | 941 | a sensual performance buoys the flimsy story, but her inner journey is largely unexplored ... | positive | negative | AMBIGUOUS | Mixed |
| sst2 | 2033 | ... a weak, manipulative, pencil-thin story that is miraculously able to entertain anyway. | negative | positive | AMBIGUOUS | Mixed; ends positive |
| sst2 | 1840 | it's rather like a lifetime special -- pleasant, sweet and forgettable. | positive | negative | AMBIGUOUS | Mixed |
| sst2 | 794 | hilariously inept and ridiculous. | positive | negative | AMBIGUOUS | Could be enjoyed as camp or criticism |
| sst2 | 664 | the structure the film takes may find matt damon and ben affleck once again looking for residuals ... trilogy that was never planned. | positive | negative | AMBIGUOUS | Snide but not clearly negative |
| sst2 | 351 | ... routine, harmless diversion and little else. | positive | negative | GOLD WRONG | Dismissive; negative |
| winogrande | 993 | The chef decided to omit the chicken ... because the _ needed to be vegetarian. (A dish / B party) | A | B | AMBIGUOUS | Both options plausible |
| winogrande | 508 | Nick struggled with unresolved trauma that Ian couldn't understand, since _ had never experienced childhood abuse. | A | B | GOLD WRONG | Ian never experienced it; twin of 507 |
| winogrande | 507 | Nick struggled with trauma that Ian couldn't understand, since _ had frequently experienced childhood abuse. | B | A | GOLD WRONG | Nick experienced it; gold flipped |
| winogrande | 643 | Maria was able to keep their weight off long term, unlike Felicia, because _ followed a crash diet. | A | B | AMBIGUOUS | Crash diet fits Felicia better, but not certain |
| winogrande | 351 | Elena brought the horse to the stables owned by Cynthia, so _ could sell the animal. | A | B | AMBIGUOUS | Either could sell |
| winogrande | 950 | The tree fell down sooner than the sapling because the roots of the _ were stronger. | A | B | GOLD WRONG | The one that fell sooner had weaker roots; sapling |
| winogrande | 740 | ...sold their products but not the lots as the _ were useless. | A | B | GOLD WRONG | Unsold item is the useless one: lots |

## Implications

Roughly a third of sampled shared errors (about 21-45%) look like clear gold errors and nearly all of the rest are genuinely ambiguous; only about 4% were clear model mistakes, so shared errors are mostly label noise or underdetermined items rather than strong-model blind spots. Agreement-based confidence therefore cannot be expected to catch many of them, and the measured accuracy/ceiling on these datasets is pessimistic by a few points (shared errors are 4.1% of items overall, up to 7% on anli and 5% on boolq). This is a limitation and caveat for the paper, not a re-scoring; the verdicts are a single-annotator judgment by Claude and carry real uncertainty, especially for the AMBIGUOUS category, and the sample (n=53) is small and not proportional across datasets.
