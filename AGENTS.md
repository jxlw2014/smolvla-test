### Develop tips
- 用`train.sh <gpu_num>`来启动ddp训练
- 用`README.md`中的`performance`来记录性能调优结果
- 不要直接改动任何库里面的代码, 有需要需要经过审查
- `train.py`是唯一的训练入口
- 所有的优化需要保证训练的数学等价性, 比如bs = 1的2gpu训练需要和bs = 2的单gpu训练基本loss一致
