"""A sentence CNN with frozen embeddings and global max pooling."""

from torch import nn

from lstm_experiments.config import GLOVE_DIM, HIDDEN_UNITS, NUM_CLASSES


class TextCNN(nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        if embeddings.ndim != 2 or embeddings.shape[1] != GLOVE_DIM:
            raise ValueError(f"Expected an embedding matrix with {GLOVE_DIM} columns.")
        self.embedding = nn.Embedding.from_pretrained(
            embeddings.float(), freeze=True, padding_idx=0
        )
        self.features = nn.Sequential(
            nn.Conv1d(GLOVE_DIM, 128, kernel_size=5),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, NUM_CLASSES),
        )

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).transpose(1, 2)
        return self.classifier(self.features(embedded).squeeze(-1))
