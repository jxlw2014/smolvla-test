### Summary
- 尝试训练 `https://huggingface.co/lerobot/smolvla_base`

### Log
- `https://www.modelscope.cn/models/lerobot/smolvla_base` 里面的train部分引入一个shape对不上的error, `embed_suffix` 固定用chunk_size = 50进行计算, 换成了`action_time_dim`

### Performance
#### Baseline
