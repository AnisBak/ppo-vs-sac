| hypothesis   | env            | evidence                                                                                                         | verdict       |
|:-------------|:---------------|:-----------------------------------------------------------------------------------------------------------------|:--------------|
| H1           | HalfCheetah-v5 | final IQM SAC 10,607 vs PPO 1,805; @300k 8,492 vs 1,463; CIs separate; Welch p=0.00592                           | supported     |
| H1           | Hopper-v5      | final IQM SAC 3,043 vs PPO 2,995; @300k 2,896 vs 2,170; CIs overlap; Welch p=0.748                               | supported     |
| H1           | Walker2d-v5    | final IQM SAC 4,210 vs PPO 3,137; @300k 1,360 vs 1,034; CIs overlap; Welch p=0.193                               | supported     |
| H1           | all            | largest relative gap on HalfCheetah-v5 (+488%)                                                                   | supported     |
| H2           | all            | SAC costs 14.5x more time per step; PPO has higher return per CPU-hour on HalfCheetah-v5, Hopper-v5, Walker2d-v5 | supported     |
| H3           | Hopper-v5      | std PPO 971 vs SAC 520 (CV 0.34 vs 0.17); drops PPO 8.0 vs SAC 11.3                                              | not supported |
| H3           | Walker2d-v5    | std PPO 1,670 vs SAC 36 (CV 0.55 vs 0.01); drops PPO 4.4 vs SAC 6.0                                              | not supported |