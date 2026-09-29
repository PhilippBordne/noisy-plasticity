"""Flax network primitives: a fully connected layer with optional layer norm, and the MLP
encoder shared by actor and critic.

Following the implementation of sbx (MIT): https://github.com/araffin/sbx
"""

from flax import linen as nn


class FCLayer(nn.Module):
    width: int
    use_ln: bool = False
    scale_ln: bool = False

    def setup(self) -> None:
        self.fc = nn.Dense(self.width, name="linear")
        if self.use_ln:
            self.ln = nn.LayerNorm(use_scale=self.scale_ln, use_bias=self.scale_ln)

        self.act = nn.relu

    def __call__(self, x):
        x = self.fc(x)
        if self.use_ln:
            x = self.ln(x)
        x = self.act(x)
        return x


class MLPEncoder(nn.Module):
    """
    Simple sequence of fully connected layers. Computing a representation.
    """

    depth: int = 2
    width: int = 256
    use_ln: bool = False
    scale_ln: bool = False

    def setup(self) -> None:
        self.layers = [
            FCLayer(
                width=self.width,
                use_ln=self.use_ln,
                scale_ln=self.scale_ln,
                name=f"fc_{layer}",
            )
            for layer in range(self.depth)
        ]

    # @nn.compact
    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)

            if i < self.depth - 1:  # Don't store output of last layer
                self.sow("intermediates", f"hidden_{i}", x)

        return x
