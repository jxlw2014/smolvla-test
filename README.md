### Summary
- 尝试训练 `https://huggingface.co/lerobot/smolvla_libero`, 使用2 * rtx5000pro

### Log
- `https://www.modelscope.cn/models/lerobot/smolvla_base` 里面的train部分引入一个shape对不上的error, `embed_suffix` 固定用chunk_size = 50进行计算, 换成了`action_time_dim`

### Performance
- baseline, single gpu + bs = 1 + naive dataset
```
Epoch: 0, iter: 1, Loss: 3.862457513809204, iter_time: 0.201, memory: 1.92 GB, items: 4.967, data time: 0.110
Epoch: 0, iter: 2, Loss: 3.15083384513855, iter_time: 0.270, memory: 1.92 GB, items: 3.704, data time: 0.181
Epoch: 0, iter: 3, Loss: 0.7916738390922546, iter_time: 0.216, memory: 1.92 GB, items: 4.635, data time: 0.130
Epoch: 0, iter: 4, Loss: 1.4382456541061401, iter_time: 0.188, memory: 1.92 GB, items: 5.329, data time: 0.101
Epoch: 0, iter: 5, Loss: 1.4167332649230957, iter_time: 0.206, memory: 1.92 GB, items: 4.850, data time: 0.120
Epoch: 0, iter: 6, Loss: 0.2846859395503998, iter_time: 0.208, memory: 1.92 GB, items: 4.802, data time: 0.122
Epoch: 0, iter: 7, Loss: 0.5827715992927551, iter_time: 0.194, memory: 1.92 GB, items: 5.163, data time: 0.108
Epoch: 0, iter: 8, Loss: 0.8084672689437866, iter_time: 0.285, memory: 1.92 GB, items: 3.507, data time: 0.194
Epoch: 0, iter: 9, Loss: 1.766521692276001, iter_time: 0.214, memory: 1.92 GB, items: 4.674, data time: 0.123
Epoch: 0, iter: 10, Loss: 0.21097974479198456, iter_time: 0.206, memory: 1.92 GB, items: 4.853, data time: 0.120
```
- Use dataloader to optimize io (in baseline data time is huge), support bs = 1 first
```
Epoch: 0, iter: 1, Loss: 3.862457513809204, iter_time: 0.097, memory: 1.92 GB, items: 10.362, data time: 0.001
Epoch: 0, iter: 2, Loss: 3.15083384513855, iter_time: 0.088, memory: 1.92 GB, items: 11.408, data time: 0.002
Epoch: 0, iter: 3, Loss: 0.7916738390922546, iter_time: 0.086, memory: 1.92 GB, items: 11.574, data time: 0.002
Epoch: 0, iter: 4, Loss: 1.4382456541061401, iter_time: 0.087, memory: 1.92 GB, items: 11.549, data time: 0.002
Epoch: 0, iter: 5, Loss: 1.4167332649230957, iter_time: 0.088, memory: 1.92 GB, items: 11.393, data time: 0.002
Epoch: 0, iter: 6, Loss: 0.2846859395503998, iter_time: 0.087, memory: 1.92 GB, items: 11.467, data time: 0.002
Epoch: 0, iter: 7, Loss: 0.5827715992927551, iter_time: 0.087, memory: 1.92 GB, items: 11.501, data time: 0.002
Epoch: 0, iter: 8, Loss: 0.8084672689437866, iter_time: 0.087, memory: 1.92 GB, items: 11.445, data time: 0.002
Epoch: 0, iter: 9, Loss: 1.766521692276001, iter_time: 0.087, memory: 1.92 GB, items: 11.460, data time: 0.002
Epoch: 0, iter: 10, Loss: 0.21097974479198456, iter_time: 0.087, memory: 1.92 GB, items: 11.478, data time: 0.002
```
- Support multi gpu training, needs to implement it first to help validate bs = 2's training
```
train.sh 1
Epoch: 0, iter: 1, Loss: 3.862457513809204, iter_time: 0.104, memory: 2.11 GB, items: 9.606, data time: 0.001
Epoch: 0, iter: 2, Loss: 3.15083384513855, iter_time: 0.099, memory: 2.11 GB, items: 10.105, data time: 0.002
Epoch: 0, iter: 3, Loss: 0.7916738390922546, iter_time: 0.098, memory: 2.11 GB, items: 10.256, data time: 0.002
Epoch: 0, iter: 4, Loss: 1.4382456541061401, iter_time: 0.097, memory: 2.11 GB, items: 10.266, data time: 0.002
Epoch: 0, iter: 5, Loss: 1.4167332649230957, iter_time: 0.098, memory: 2.11 GB, items: 10.228, data time: 0.002
Epoch: 0, iter: 6, Loss: 0.2846859395503998, iter_time: 0.097, memory: 2.11 GB, items: 10.260, data time: 0.002
Epoch: 0, iter: 7, Loss: 0.5827715992927551, iter_time: 0.098, memory: 2.11 GB, items: 10.249, data time: 0.002
Epoch: 0, iter: 8, Loss: 0.8084672689437866, iter_time: 0.098, memory: 2.11 GB, items: 10.254, data time: 0.002
Epoch: 0, iter: 9, Loss: 1.766521692276001, iter_time: 0.097, memory: 2.11 GB, items: 10.289, data time: 0.002
Epoch: 0, iter: 10, Loss: 0.21097974479198456, iter_time: 0.098, memory: 2.11 GB, items: 10.227, data time: 0.002

train.sh 2
Epoch: 0, iter: 1, Loss: 3.8555681705474854, iter_time: 0.126, memory: 2.11 GB, items: 15.828, data time: 0.001
Epoch: 0, iter: 2, Loss: 2.736060619354248, iter_time: 0.109, memory: 2.11 GB, items: 18.422, data time: 0.002
Epoch: 0, iter: 3, Loss: 1.2446398735046387, iter_time: 0.102, memory: 2.11 GB, items: 19.533, data time: 0.002
Epoch: 0, iter: 4, Loss: 1.9666821956634521, iter_time: 0.102, memory: 2.11 GB, items: 19.642, data time: 0.002
Epoch: 0, iter: 5, Loss: 1.810656189918518, iter_time: 0.101, memory: 2.11 GB, items: 19.794, data time: 0.002
Epoch: 0, iter: 6, Loss: 0.8299152851104736, iter_time: 0.104, memory: 2.11 GB, items: 19.196, data time: 0.002
Epoch: 0, iter: 7, Loss: 0.9485183358192444, iter_time: 0.101, memory: 2.11 GB, items: 19.708, data time: 0.002
Epoch: 0, iter: 8, Loss: 1.122713327407837, iter_time: 0.109, memory: 2.11 GB, items: 18.391, data time: 0.002
Epoch: 0, iter: 9, Loss: 1.4707990884780884, iter_time: 0.103, memory: 2.11 GB, items: 19.481, data time: 0.002
Epoch: 0, iter: 10, Loss: 0.5500363111495972, iter_time: 0.102, memory: 2.11 GB, items: 19.669, data time: 0.002
```
- Support batch > 1's training
```
gpu = 1 + bs = 2 + total two samples + deterministic training
Epoch: 0, iter: 0, Loss: 0.20368692278862, iter_time: 0.658, memory: 2.11 GB, items: 3.038, data time: 0.144

gpu = 2 + bs = 1 + total two samples + deterministic training
Epoch: 0, iter: 0, Loss: 0.201785147190094, iter_time: 0.671, memory: 2.12 GB, items: 2.979, data time: 0.146

gpu = 1 + bs = 1 test, disable deterministic training
Epoch: 0, iter: 1, Loss: 3.862457513809204, iter_time: 0.107, memory: 2.11 GB, items: 9.386, data time: 0.001
Epoch: 0, iter: 2, Loss: 3.15083384513855, iter_time: 0.101, memory: 2.11 GB, items: 9.890, data time: 0.002
Epoch: 0, iter: 3, Loss: 0.7916738390922546, iter_time: 0.098, memory: 2.11 GB, items: 10.207, data time: 0.002
Epoch: 0, iter: 4, Loss: 1.4382456541061401, iter_time: 0.098, memory: 2.11 GB, items: 10.243, data time: 0.002
Epoch: 0, iter: 5, Loss: 1.4167332649230957, iter_time: 0.098, memory: 2.11 GB, items: 10.205, data time: 0.002
Epoch: 0, iter: 6, Loss: 0.2846859395503998, iter_time: 0.099, memory: 2.11 GB, items: 10.131, data time: 0.002
Epoch: 0, iter: 7, Loss: 0.5827715992927551, iter_time: 0.097, memory: 2.11 GB, items: 10.259, data time: 0.002
Epoch: 0, iter: 8, Loss: 0.8084672689437866, iter_time: 0.099, memory: 2.11 GB, items: 10.150, data time: 0.002
Epoch: 0, iter: 9, Loss: 1.766521692276001, iter_time: 0.098, memory: 2.11 GB, items: 10.246, data time: 0.002
Epoch: 0, iter: 10, Loss: 0.21097974479198456, iter_time: 0.101, memory: 2.11 GB, items: 9.894, data time: 0.002

gpu = 1 + bs = 128 to dryrun, make incompatible change below, so needs to use current code as new baseline
train_dataset = LeRobotDataset(
        "/dataset_rc/smolvla/libero/libero",
        delta_timestamps=build_delta_timestamps(raw_policy.config),
    )
single gpu
Epoch: 0, iter: 0, Loss: 0.4112228751182556, iter_time: 23.017, memory: 41.63 GB, items: 5.561, data time: 19.710
Epoch: 0, iter: 1, Loss: 0.9482345581054688, iter_time: 1.307, memory: 42.04 GB, items: 97.923, data time: 0.001
Epoch: 0, iter: 2, Loss: 0.6730669140815735, iter_time: 1.181, memory: 42.04 GB, items: 108.364, data time: 0.039
Epoch: 0, iter: 3, Loss: 0.6809400916099548, iter_time: 1.178, memory: 42.04 GB, items: 108.667, data time: 0.049
Epoch: 0, iter: 4, Loss: 0.5808618068695068, iter_time: 1.164, memory: 42.04 GB, items: 109.993, data time: 0.049
Epoch: 0, iter: 5, Loss: 0.8219212293624878, iter_time: 1.150, memory: 42.04 GB, items: 111.348, data time: 0.046
Epoch: 0, iter: 6, Loss: 0.523069441318512, iter_time: 1.120, memory: 42.04 GB, items: 114.310, data time: 0.047
Epoch: 0, iter: 7, Loss: 0.5440942645072937, iter_time: 1.158, memory: 42.04 GB, items: 110.562, data time: 0.046
Epoch: 0, iter: 8, Loss: 0.7359038591384888, iter_time: 1.218, memory: 42.04 GB, items: 105.048, data time: 0.04

two gpus
Epoch: 0, iter: 0, Loss: 0.3969312012195587, iter_time: 48.781, memory: 41.63 GB, items: 5.248, data time: 41.614
Epoch: 0, iter: 1, Loss: 0.8575096130371094, iter_time: 1.242, memory: 41.63 GB, items: 206.109, data time: 0.000
Epoch: 0, iter: 2, Loss: 0.6581668853759766, iter_time: 1.341, memory: 41.63 GB, items: 190.887, data time: 0.032
Epoch: 0, iter: 3, Loss: 0.5310485363006592, iter_time: 1.076, memory: 41.63 GB, items: 237.886, data time: 0.044
Epoch: 0, iter: 4, Loss: 0.6971417665481567, iter_time: 1.122, memory: 41.63 GB, items: 228.199, data time: 0.046
Epoch: 0, iter: 5, Loss: 0.7325383424758911, iter_time: 1.110, memory: 41.63 GB, items: 230.577, data time: 0.050
Epoch: 0, iter: 6, Loss: 0.5092726349830627, iter_time: 1.095, memory: 41.63 GB, items: 233.835, data time: 0.042
Epoch: 0, iter: 7, Loss: 0.49360352754592896, iter_time: 1.076, memory: 41.63 GB, items: 237.925, data time: 0.048
Epoch: 0, iter: 8, Loss: 0.4687861204147339, iter_time: 1.099, memory: 41.63 GB, items: 232.995, data time: 0.062
```
- add mfu metric + use flash attn
```
batch_size = 128 + eager + single gpu
Epoch: 0, iter: 0, Loss: 0.4115085303783417, iter_time: 24.517, memory: 25.17 GB, consumed items: 5.221, data time: 20.277, mfu: 1.3%
Epoch: 0, iter: 1, Loss: 0.9469462037086487, iter_time: 1.079, memory: 25.55 GB, consumed items: 118.669, data time: 0.026, mfu: 30.3%
Epoch: 0, iter: 2, Loss: 0.6734438538551331, iter_time: 1.005, memory: 25.55 GB, consumed items: 127.335, data time: 0.034, mfu: 32.4%
Epoch: 0, iter: 3, Loss: 0.6802099347114563, iter_time: 1.004, memory: 25.55 GB, consumed items: 127.447, data time: 0.037, mfu: 32.4%
Epoch: 0, iter: 4, Loss: 0.5803603529930115, iter_time: 0.995, memory: 25.55 GB, consumed items: 128.646, data 

batch_size = 128 + sdpa + single gpu
Epoch: 0, iter: 0, Loss: 0.4115085303783417, iter_time: 24.713, memory: 25.17 GB, consumed items: 5.179, data time: 20.907, mfu: 1.3%
Epoch: 0, iter: 1, Loss: 0.9468647837638855, iter_time: 1.148, memory: 25.55 GB, consumed items: 111.482, data time: 0.001, mfu: 28.5%
Epoch: 0, iter: 2, Loss: 0.6734994649887085, iter_time: 1.102, memory: 25.55 GB, consumed items: 116.181, data time: 0.038, mfu: 29.5%
Epoch: 0, iter: 3, Loss: 0.6806839108467102, iter_time: 1.112, memory: 25.55 GB, consumed items: 115.079, data time: 0.037, mfu: 29.3%
Epoch: 0, iter: 4, Loss: 0.5809022188186646, iter_time: 1.044, memory: 25.55 GB, consumed items: 122.607, data time: 0.034, mfu: 30.8%
```
- use amp training, did not find mfu and items gain
```
batch size = 128 + sdpa + single gpu + amp
Epoch: 0, iter: 0, Loss: 0.41128236055374146, iter_time: 25.483, memory: 24.82 GB, consumed items: 5.023, data time: 22.596, mfu: 1.3%
Epoch: 0, iter: 1, Loss: 0.9466160535812378, iter_time: 1.142, memory: 25.19 GB, consumed items: 112.040, data time: 0.001, mfu: 28.6%
Epoch: 0, iter: 2, Loss: 0.6722437143325806, iter_time: 1.157, memory: 25.19 GB, consumed items: 110.652, data time: 0.036, mfu: 28.1%
Epoch: 0, iter: 3, Loss: 0.6796755790710449, iter_time: 1.155, memory: 25.19 GB, consumed items: 110.822, data time: 0.034, mfu: 28.2%
Epoch: 0, iter: 4, Loss: 0.5828338861465454, iter_time: 1.205, memory: 25.19 GB, consumed items: 106.242, data time: 0.030, mfu: 26.7%
Epoch: 0, iter: 5, Loss: 0.8214362263679504, iter_time: 1.384, memory: 25.19 GB, consumed items: 92.508, data time: 0.030, mfu: 23.2%
Epoch: 0, iter: 6, Loss: 0.5254285931587219, iter_time: 1.163, memory: 25.19 GB, consumed items: 110.055, data time: 0.032, mfu: 27.6%
Epoch: 0, iter: 7, Loss: 0.5455244183540344, iter_time: 1.135, memory: 25.19 GB, consumed items: 112.816, data time: 0.028, mfu: 28.3%
Epoch: 0, iter: 8, Loss: 0.7359373569488525, iter_time: 1.118, memory: 25.19 GB, consumed items: 114.532, data time: 0.033, mfu: 29.1%
Epoch: 0, iter: 9, Loss: 0.4698958992958069, iter_time: 1.460, memory: 25.19 GB, consumed items: 87.661, data time: 0.036, mfu: 22.3%
Epoch: 0, iter: 10, Loss: 0.764618456363678, iter_time: 1.193, memory: 25.19 GB, consumed items: 107.297, data time: 0.036, mfu: 27.3%
Epoch: 0, iter: 11, Loss: 0.4145561754703522, iter_time: 2.523, memory: 25.19 GB, consumed items: 50.739, data time: 0.034, mfu: 12.9%
Epoch: 0, iter: 12, Loss: 0.43300366401672363, iter_time: 1.417, memory: 25.19 GB, consumed items: 90.305, data time: 0.002, mfu: 23.0%
Epoch: 0, iter: 13, Loss: 0.5472015142440796, iter_time: 1.071, memory: 25.19 GB, consumed items: 119.563, data time: 0.037, mfu: 30.0%
Epoch: 0, iter: 14, Loss: 0.4526555836200714, iter_time: 1.363, memory: 25.19 GB, consumed items: 93.939, data time: 0.032, mfu: 23.5%
Epoch: 0, iter: 15, Loss: 0.4776507616043091, iter_time: 1.079, memory: 25.19 GB, consumed items: 118.653, data time: 0.030, mfu: 29.8%
Epoch: 0, iter: 16, Loss: 0.5043137669563293, iter_time: 1.117, memory: 25.19 GB, consumed items: 114.585, data time: 0.036, mfu: 28.8%
Epoch: 0, iter: 17, Loss: 0.43110018968582153, iter_time: 1.100, memory: 25.19 GB, consumed items: 116.320, data time: 0.035, mfu: 29.2%
Epoch: 0, iter: 18, Loss: 0.5751174092292786, iter_time: 1.219, memory: 25.19 GB, consumed items: 104.965, data time: 0.036, mfu: 26.3%
Epoch: 0, iter: 19, Loss: 0.5654435753822327, iter_time: 1.398, memory: 25.19 GB, consumed items: 91.529, data time: 0.030, mfu: 23.0%
Epoch: 0, iter: 20, Loss: 0.489843487739563, iter_time: 1.237, memory: 25.19 GB, consumed items: 103.447, data time: 0.002, mfu: 26.0%
Epoch: 0, iter: 21, Loss: 0.5188141465187073, iter_time: 1.070, memory: 25.19 GB, consumed items: 119.663, data time: 0.034, mfu: 30.0%
Epoch: 0, iter: 22, Loss: 0.5729502439498901, iter_time: 1.091, memory: 25.19 GB, consumed items: 117.320, data time: 0.037, mfu: 29.1%
```
- Fix video decoder, use apt install ffmpeg
```
gpu = 1 + bs = 128

0.001, mfu: 23.5%
Epoch: 0, iter: 2, Loss: 0.6737282276153564, iter_time: 0.948, memory: 25.55 GB, consumed items: 135.009, data time: 0.041, mfu: 34.3%
Epoch: 0, iter: 3, Loss: 0.6806225180625916, iter_time: 0.949, memory: 25.55 GB, consumed items: 134.905, data time: 0.042, mfu: 34.3%
Epoch: 0, iter: 4, Loss: 0.5805796384811401, iter_time: 0.926, memory: 25.55 GB, consumed items: 138.193, data time: 0.042, mfu: 34.7%
Epoch: 0, iter: 5, Loss: 0.8212044835090637, iter_time: 1.129, memory: 25.55 GB, consumed items: 113.333, data time: 0.039, mfu: 28.5%
Epoch: 0, iter: 6, Loss: 0.5234572291374207, iter_time: 0.908, memory: 25.55 GB, consumed items: 140.996, data time: 0.039, mfu: 35.4%
```
- Fused kernels?
```
```
- TODO make training mfu stable in 35% or better
```
```
