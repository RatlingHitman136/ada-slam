# Indoor initial testing

Ported and prepareed a following pipeline: dump SLAM depth during first initial run, then LoRA-train VGGT on it and lastly rerun hislam using trained adapted. Later this approach/pipeline is called prefix adaptation.
The initial testing of this approach happened on Replica room0–2 and TUM fr1_room. The results showed absolutely no improvemnt in terms of ATE, however potential improvements in pure depth prediction, which in itself did not affect the quality of created trajectories. 

- **ATE results** - TUM fr1_room: Omnidata 0.062, frozen VGGT 0.056, adapted 0.053 m.

These results are all within noise floor and show 2 things:
- VGGT is already really good on these datasets (indoor) and does no need adaptation approach
- Since most scenes are rather simple, VGGT has no benefit over omnidata, although being a larger and more capable model.

# Rellis3D prefix adaptation

First proper test appered on RELLIS3D as this dataset and its single sequence is in complete different domain to indoor simple scenes - outdoor complex forest like env. For results on this sequence we still used a prefix adaptation pipeline with only modification - different schedules of how kfs are fed to the VGGT for adaptation. 

This modified prefix adaptation contained 3 adaptation schedules:
- normal - each epoch is default schedule that feeds all kfs in the training set randomly shuffled with small batch size of within 5.
- online - each kf is fed one by one and trained for 5 times before going to the next one
- wonline - similar to online, however instead of single kf, I used window with different sizes of previous to current keyframes.

Another major target during this stage was to use only small prefix for the adaptation and the smaller - the better.

There are many experiment runs for this stage, all of the results are saved in the notion: [notion](https://app.notion.com/p/3c20ede35c5d80578145f35d647906d0?v=a7f63c5098e94a8f84a444f4c8dade06)

The bottom line of these results - best achieved ate was around 22-24m with omnidata and base VGGT being around 31-33m. Additionally by running so called oracle prior (using gt depth as prior) achieved result was around 23m, so this is speculated to be the best it is possible to achieve with hislam2. Additionally the results showed that the same results was achievable regardless of the adpatation schedule and with as little as 20kfs. With only 10kfs the best I could manage was around 27-28m. 

Also another major point - using less kfs does not mean faster adpatation. When using less different kfs I needed to run for more steps and more visits over each kfs with the total cost in visits of kfs being around the same number for most of the best runs. The reason for such behavior is thought to be the fact that for VGGT this domain of the forest is very differnt from the training data and we need atleast a certain amount of update steps to change weights enough for it to start being usefull in this domain. Tests showed that tweaking learning rate may be beneficial for shorter adaptation.

# Rellis3D continuous adaptation

This stage tried to diverge from prefix adaptation into first attampt in continuous adaptation, where all 3 distinct stages in prefix adaptations were merged together with following logic:

Before we create depth prior for current kf, we adapt on keyframe that came "lag" kfs behind us, with lag being a hyperparameter. Here I have tested both online and wonline schedules as they were defined previously. 

The results around this approach are here: [notion online](https://app.notion.com/p/3c20ede35c5d806c9931d96c11a2130b?v=78ee34fbbf09474d8f650b95d6f2b34c)

The bottom line here was that basically the same results were reached (24-25m), however no smart selections of keyframes was done in this approach, but many other hyperparameters were tested.

# KITTI approaches 

After the best possible results from RELLIS were achieved and the idea of smart adpatation became our target - we decided to move to another dataset, since tests on rellis showed that for that particular sequence there was no need in continuous adaptation, since prefix was just as good and the whole problem was more of a domain gap than domain changes within a run, or something that the model has to adapt to continuously.

Starting on single kitti sequence for most results it was decided to test on only the first 1000 frames of the whole sequence since it is a very large one.

The initial testing with continous adaptation from last chapter of rellis3d deliver a null results. However following things were identified:
- main source and reason of large ates is scale drift, which happens when the skale of realworld continuously decreases or increases within a run. 
- main source of this scale drift comes from turns, especially sharp ones, like many 90 degree car turns.
- here was proven that increase in pure depth quality prediction has no to negative effect on the ate and scale drift.

After discovering these foundings - I decided to inspect the depth distribution and scale distribution and figured out that one way to improve scale before it comes in jdsa is to add an offset in disparity of make a fixed max depth. (which is kinda basically same approach from different sides) And I was able to produce these results on first 1000 frames:

- Omnidata / frozen VGGT - 11.4 / 15.6
- True-depth oracle - 7.0
- Online adaptation, best recipe - 15.1
- Gauge-normalised objective (3 seeds) - 14.6
- Omnidata, far clamp @ceil1.45 - 3.8
- Frozen VGGT, disparity offset @ped1 - 3.7

First and major - here it was, when I found out that the way we previously normalized dept for VGGT adaptations (since VGGT was trained on normalized data) was different to the paper, thus a small rewrite was issued.

The rewrite as you can see improved over previous adaptation, but did not solve the issue at all.

Next thing - the oract results were not the best and the ceil/ped approaches performed remarcably better, however they are different from what we are trying to do in this paper thus we decided to note it as poitnetially somethig else to look into later post this paper.

To sum up, unfortunately I was not able to produce adaptation that performed better than omni, although we can see that adaptation did not hurt the VGGT and some cases performed like 5-7% better:)

The theory of why it happened - after verifying the training set for the VGGT model, I discovered, that it was trained on virtual kitti, and compared to later dataset KITTI has high quality video input, so my ideas were that VGGT was aready good enough in terms of depth prediction on KITTI, so that adpatation did not improve it and thus had no effect on the final result.

# M2DGR continuous adaptation

After finding no improvements on previous dataset, I moved on to this one. 
After running same online pipeline without any smart way of deciding on what to train, I confirmed the potential imporvements on this dataset, so continued to develop this smart kf selection method. 

Also it was confirmed even more on this dataset - that the major source of drift comes from turns and from some sequences, where quality or lighning was bad, so it breaks the tracker in general. 

Most tests happened on following sequences: street_01, street_02, street_03 with some tests on street_04. 

street_03 turned out to be camera moving in circles revisiting same locations over and over for many times and although there were a lot of turns - all the adpatation/frozen results were more or less flip of a coin. The reason is that with pgba off - there still is final global ba and it managed to fix many scale issues until the very last part of the sequence, where it was more of a coin flip as to in which direction will that part scale. UP - worse ate, down - better ate. And if that part to be removed from ate calculation over the full route - there was no improevements at all, for a pretty long sequence the ate was aroun 0.5m, which is increadibly small. With pgba on - this flip dissapered since there was no moment when drift was able to increase that far and it was corrected very often. So for future - I will not mention any results on this sequence.

street_04 on the other hand was a long very slow turning circle, where the adaptation should have had good improvements, howeve due to poor quality of video and it being night time - the tracker broke very often and withouth source of good pseudo gt, for us to adapt vggt, no results really followed. One thing to note that omnidata performed better than vggt - 41 m against 101m and adaptations were within range of 95 - 103m

Now 2 other sequences already had pretty good results, but based on these sequences following decision mechanisms were initially designed:
- hi/lo loss gates. The idea is to run VGGT first on the selected sample and calculate its loss to pseudo GT, with low loss - nothing new, no reason to adapt and high loss - the pseudo gt is probably corrupted, so better not adapt on it.
- turn gate. Mechanism to detect when the camera is performing a turn. The idea was that since the most drift comes from turns - the gt during those turns may be corrupted, thus skip training on it. 
- reprojection error gate. Talking 2 frames behind current frame - we reproject depth on the current and calculate how similar it is to what pseudo gt is. 

Additionallt to sparsen the training kf count a schedule was designed where we train on every nth keyframe - basically skipping most of them.

After running several tests following was figured out:
- very sparse training is actually better, it helps preserve scale consistency more if during each step we see as much back as possible.
- reprojection gate was kinda useless and rejected areas, where hi or turn gate already did their job + often did not reject what actually already failed, since drift failure will be consistent within 2 previous kf, but not much earlier
- lo loss gate didnt really speed up anything, it maybe rejected couple of kfs, but not drastic change
- it is not really bad to adapt during turn, not after the turn and as later was figured out - it is better to adapt just before it.

Here the MOST IMPORTANT findings were made - what important for consistent scale is:
- early anchor - several kfs, that we adapt early (like start of the first straight) and that this anchor is visible during every adaptation step to keep the scale anchored to the selected kfs.
- this anchor can be more or less random, it is best kept equidistant in the first straight, but making it more random still does the trick.
- adapt only before turns

For the last part a new better turn detector was developed, if needed I can tell more about it later. The idea of it is to detect where the turn starts and to adapt on anchor + all pre turn keyframes that came before it. And here a massive improvements were found

# Final stable aprroach

Final approach comes in 3 phases for every sequence:

1. Phase 0 (domain adaptation): something similar two what was found out on rellis, we take first nkfs of the sequence and run normal adaptation for given amount of steps to prepare model for the domain, where we are going to work.
2. Phase 1 (Anchor selection): during the begining of the sequence we select n anchor kfs, that are separated by fixed window. Later these kfs are going to be part of each training window
3. Phase 2 (Turn detection): then we continue with normal hislam2 pipeline until our turn detector finds first turn. Then we pick the kf that it triggered as before turn and do a single several step adaptation with anchor kfs + all previous pre turn kfs + cur pre turn kf as training data

With this approach the more turns and the longer sequence - the longer it will take to adapt, however we will meet the limit of vram and hislam2 before it will actually become a problem, since our adaptation is rather sparse.

I have ran this approach on all datasets starting from rellis 3d with following results:
- on Rellis was able to achieve simliar results as to prefix adaptation - 25m (yeah, not 23, but still a noticeable improvement) and much faster than whichever best prefix adaptation took us.
- on Kitti unfortunately similar to what we achieved previously - no improvement
- on M2DGR:
    - street_01: omni/frozen vggt/phases - 53.4/37.7/27.9
    - street_02: omni/frozen vggt/phases - 165.9/124.8/44.6


# Some maybe even better for future findings

During kitti - You told me about the modification in kernel that introduces prior genrated by vggt to ba and not onyl at  jdsa step. At that time I told you that it showed massive improvements but needs to be twicked and is separate work.

For sake of testing and cause I was curios - I ran it on all other datasets. And I ran it without tweaking in between datasets - same aproach for all of them with following results:

| Scene | Omnidata ATE (m) | Frozen VGGT ATE (m) | Adapting VGGT ATE (m) |
| --- | --- | --- | --- |
| M2DGR street_01 (725 m) | 28.0 | 5.6 | 9.0 (9.7 / 8.5 / 8.9) |
| M2DGR street_02 (1452 m) | 58.4 | 109.6 | 51.0 (39.1 / 63.8 / 50.2) |
| M2DGR street_03 (418 m) | 19.1 | 5.8 | 0.93 (1.10 / 0.90 / 0.80) |
| KITTI 00 full (3.7 km) | 124 | 30.1 | 23.9 (1 run) |
| RELLIS 00000 (332 m) | 33 | 25.6 | 23.2 (1 run) |

Here we can see massive kitti and street_01 imrpovements. Similar to what we now have street_02 and rellis improvements.

Although this is kinda out of scope for the paper and would require modification to hislam2, I kinda think that this may deliver way better improvments and better behaviour during turns to the hislam.

Maybe worth something like hislam2.5 paper or even if cleaned up further hislam3 paper :)