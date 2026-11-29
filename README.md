### Summary
- 尝试训练 `https://huggingface.co/lerobot/smolvla_libero`

### Log
- `https://www.modelscope.cn/models/lerobot/smolvla_base` 里面的train部分引入一个shape对不上的error, `embed_suffix` 固定用chunk_size = 50进行计算, 换成了`action_time_dim`

### Performance
- baseline
```
single gpu + bs = 1

Epoch: 0, iter: 200, Loss: 0.8674495220184326, iter_time: 0.211, memory: 1.92 GB, items: 4.741, data time: 0.121
```
