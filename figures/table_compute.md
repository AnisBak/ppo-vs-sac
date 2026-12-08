| env            | algo   |   laptop runs |   train hours / run |   final return / CPU-hour | hours to threshold (median)   |
|:---------------|:-------|--------------:|--------------------:|--------------------------:|:------------------------------|
| HalfCheetah-v5 | PPO    |             5 |                0.67 |                     2,704 | -                             |
| Hopper-v5      | PPO    |             5 |                0.74 |                     3,845 | 0.13                          |
| Walker2d-v5    | PPO    |             5 |                0.75 |                     3,949 | 0.32                          |

Benchmark [benchmark_speed_kaggle_cpu.json] (4 concurrent workers): PPO 0.68 h / 1M steps, SAC 9.94 h / 1M steps (14.5x)
