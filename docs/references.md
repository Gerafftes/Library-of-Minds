# Library of Minds references

## Hugging Face discussion

- [Original project announcement](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117)
- [Gerafftes’s 2+2 example](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/2)
- [John6666’s frozen-core experiments, measurements and reproduction code](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/3)
- [Follow-up on Q8 conversion, search and the behavioral atlas](https://discuss.huggingface.co/t/library-of-minds-a-library-of-babel-for-untrained-transformers/193117/4)

## Research papers

- Zhong and Andreas trained input and output layers around a fixed, randomly initialized transformer core. [Algorithmic Capabilities of Random Transformers](https://arxiv.org/abs/2410.04368)
- Qiu et al. used evolution strategies to fine-tune pretrained language models. [Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning](https://arxiv.org/abs/2509.24372)
- Mouret and Clune introduced MAP-Elites to keep high-performing candidates across different regions of behavior space. [Illuminating Search Spaces by Mapping Elites](https://arxiv.org/abs/1504.04909)

See how the project [reproduced John's experiments](frozen-core-reproduction.md) and [adapted the three methods](phase-7.4-methodology.md#literature-and-transfer).
