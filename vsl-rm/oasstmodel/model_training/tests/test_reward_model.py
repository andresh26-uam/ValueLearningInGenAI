from model_training.models.reward_model import GPTNeoXRewardModel, GPTNeoXRewardModelConfig
from transformers import AutoModelForSequenceClassification


def test_reward_model_loads_with_transformers_five(tmp_path):
    config = GPTNeoXRewardModelConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    GPTNeoXRewardModel(config).save_pretrained(tmp_path)

    loaded = AutoModelForSequenceClassification.from_pretrained(tmp_path)

    assert isinstance(loaded, GPTNeoXRewardModel)
