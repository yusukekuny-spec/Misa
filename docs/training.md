# Training: rules, rehearsal and what is still needed

**Decided by the owner on 2027-01-01: no model is trained.** Training a look (6.4) and the hardware decision for it (6.5) are dropped. This page stays as a
record.

Nothing in Misa is trained on anybody's pictures. This page holds the rules a training would follow and the result of a rehearsal with people
drawn from random numbers. Real training needs the owner's yes, pictures with training rights, and hardware.

## Before anything is collected (6.1)
- Every picture and model goes into a private list first: `./misa.sh --pools`. "May be judged", "may be used for fitting" and "may be used for
  training" are separate answers. No entry means no.
- One person stays in one pool with every outfit, hairstyle, crop and mirror image. When a permission is withdrawn, the list names everything
  made from it.
- A picture made by a generator needs that generator's terms checked as well.

## Matching pictures (6.2)
`./misa.sh --hair-pilot render` draws each person with colour, hair mask, part numbers and depth from the same moment. The plan is written and
its checksum kept before the first picture; incomplete pictures are left out of the index. For real characters use `--paired-views`.

## The smallest useful task (6.3)
Task: mark the hair in a picture. The plan fixes people per part, pictures, epochs, stopping rule and the rule for winning: the learned way must
beat the fixed colour rule by 0.03 in mean overlap, must not be worse on the worst tenth, and must also win on pictures made elsewhere.

Rehearsal of 2026-12-31: 200 drawn people, 1,400 pictures of 128 pixels, 14 epochs, 228,000 weights, 4 processor threads.

| Judged on | Learned: overlap, worst tenth | Fixed rule: overlap, worst tenth |
|---|---|---|
| 28 drawn people never seen | 0.944, 0.891 | 0.920, 0.893 |
| one private character, 3 outfits, 7 views each | 0.78 to 0.84, 0.69 to 0.75 | 0.93 to 0.97, 0.84 to 0.96 |

Decision: keep the fixed rule. The learned way is a little better on drawings and clearly worse on a finished character, because the drawings
are too simple. More of the same drawings would not change that; approved real characters would. The fixed rule knows the part colours of
such a character, a photograph would be harder for it.

## Training a look (6.4): the frozen protocol
Not started. It may start only when the list holds approved originals of several different people.
1. **Goal in words** first: depth of the eyes, form of the lids, proportions, grouping of the hair, material. Appearance and shape are separate.
2. **Frozen before the first step:** list revision, starting model, which weights move, seed, schedule, preprocessing, stopping rule, command.
3. **Judged on** people never seen, unknown hairstyles, hard profiles, low contrast, covered eyes. Methods in random order without names.
4. **Reasons to stop:** the nearest training picture is found again in a result; different people start to look like one; asymmetry disappears;
   a known outfit appears unasked. `--identity` compares the faces.
5. **Always reversible:** the earlier model and the fixed way stay installed.

## Is more hardware worth it? (6.5)
`./misa.sh --hair-pilot cost RATES.json` works out the cost of one accepted result from power, equipment and your time, for a good, a usual and a
bad case. Take the attempts and hours from the PC kit (`tests/pc/`), and use your own rates. Training in the rehearsal took five and a half minutes and at most
1 GB of memory on a processor. If looking at results costs more than making them, a faster card changes little.
