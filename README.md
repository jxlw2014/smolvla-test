### Summary
- 尝试训练 `https://huggingface.co/lerobot/smolvla_libero`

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

```
