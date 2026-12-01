"""
Model: Transformer encoder with a global token, applied to every weighted view of a molecule.

Input shapes (batch B, views V, atoms A=29, features F):
    weights : (B, V)          view weights (0 for padded views)
    atoms   : (B, V, A, F)    atom features; padded atoms are all zeros

Two encoder versions are available:
    "global"  : one learnable global token is placed in front of the atoms once and passes through
                all L blocks; padded atoms are masked in every block (as described in the paper).
    "mean"    : no global token; the view representation is the mean of the atom outputs
                (ablation "no_global_token").
    "legacy"  : exact behavior of the original notebook (qm9_analysis.ipynb). Note that in that
                code every block adds a NEW global token, the read-out token has passed through only
                the last block, and padded atoms are only masked in the first block. Kept so the
                old results can be compared with the corrected model.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


# ---------------------------------------------------------------------------
# Corrected encoder (default)
# ---------------------------------------------------------------------------

class SelfAttention(layers.Layer):
    """Single-head scaled dot-product self-attention with key masking, residual and LayerNorm."""

    def __init__(self, d_k=32, d_v=None, **kwargs):
        super().__init__(**kwargs)
        self.d_k, self.d_v = d_k, d_v

    def build(self, input_shape):
        f = int(input_shape[-1])
        d_v = self.d_v or f
        init = "glorot_uniform"
        self.W_q = self.add_weight(name="W_q", shape=(f, self.d_k), initializer=init)
        self.W_k = self.add_weight(name="W_k", shape=(f, self.d_k), initializer=init)
        self.W_v = self.add_weight(name="W_v", shape=(f, d_v), initializer=init)
        self.W_o = self.add_weight(name="W_o", shape=(d_v, f), initializer=init)
        self.norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x, mask):
        # x: (N, T, F), mask: (N, T) bool, True = real token
        q = tf.matmul(x, self.W_q)
        k = tf.matmul(x, self.W_k)
        v = tf.matmul(x, self.W_v)
        scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.cast(self.d_k, x.dtype))
        key_mask = mask[:, tf.newaxis, :]                       # mask padded atoms as keys
        scores = tf.where(key_mask, scores, tf.constant(-1e9, scores.dtype))
        attn = tf.nn.softmax(scores, axis=-1)
        out = tf.matmul(tf.matmul(attn, v), self.W_o)
        return self.norm(x + out)


class FeedForward(layers.Layer):
    def __init__(self, d_ff=64, **kwargs):
        super().__init__(**kwargs)
        self.d_ff = d_ff

    def build(self, input_shape):
        f = int(input_shape[-1])
        self.fc1 = layers.Dense(self.d_ff, activation="relu")
        self.fc2 = layers.Dense(f)
        self.norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x):
        return self.norm(x + self.fc2(self.fc1(x)))


class ViewEncoder(layers.Layer):
    """Encodes every view into one vector. Output: (B, V, F)."""

    def __init__(self, num_blocks=3, d_k=32, d_ff=64, readout="global", **kwargs):
        super().__init__(**kwargs)
        self.num_blocks, self.d_k, self.d_ff, self.readout = num_blocks, d_k, d_ff, readout

    def build(self, input_shape):
        f = int(input_shape[-1])
        self.feature_dim = f
        if self.readout == "global":
            self.global_token = self.add_weight(name="global_token", shape=(1, 1, f), initializer="glorot_uniform")
        self.attn = [SelfAttention(self.d_k, None, name=f"attn_{i}") for i in range(self.num_blocks)]
        self.ffn = [FeedForward(self.d_ff, name=f"ffn_{i}") for i in range(self.num_blocks)]

    def call(self, atoms):
        b = tf.shape(atoms)[0]
        v = tf.shape(atoms)[1]
        a = tf.shape(atoms)[2]
        x = tf.reshape(atoms, [-1, a, self.feature_dim])                 # (B*V, A, F)
        mask = tf.reduce_any(tf.not_equal(x, 0.0), axis=-1)               # real atoms
        if self.readout == "global":
            g = tf.tile(self.global_token, [tf.shape(x)[0], 1, 1])
            x = tf.concat([g, x], axis=1)                                 # global token added ONCE
            mask = tf.concat([tf.ones([tf.shape(x)[0], 1], tf.bool), mask], axis=1)
        for attn, ffn in zip(self.attn, self.ffn):
            x = ffn(attn(x, mask))
        if self.readout == "global":
            out = x[:, 0, :]
        else:  # masked mean over real atoms
            m = tf.cast(mask, x.dtype)[..., tf.newaxis]
            out = tf.reduce_sum(x * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)
        return tf.reshape(out, [b, v, self.feature_dim])


# ---------------------------------------------------------------------------
# Legacy encoder: faithful port of the original notebook layers
# ---------------------------------------------------------------------------

class LegacyAttentionWithGlobalToken(layers.Layer):
    def __init__(self, d_k=32, d_v=16, **kwargs):
        super().__init__(**kwargs)
        self.d_k, self.d_v = d_k, d_v
        self.norm = layers.LayerNormalization(axis=-1, epsilon=1e-6)

    def build(self, input_shape):
        self.num_atoms = input_shape[2]
        self.feature_dim = int(input_shape[3])
        f = self.feature_dim
        self.W_q = self.add_weight(name="W_q", shape=(f, self.d_k), initializer="glorot_uniform")
        self.W_k = self.add_weight(name="W_k", shape=(f, self.d_k), initializer="glorot_uniform")
        self.W_v = self.add_weight(name="W_v", shape=(f, self.d_v), initializer="glorot_uniform")
        self.W_o = self.add_weight(name="W_o", shape=(self.d_v, f), initializer="glorot_uniform")
        self.global_token = self.add_weight(name="global_token", shape=(1, 1, 1, f), initializer="glorot_uniform")

    def call(self, inputs):
        b, v = tf.shape(inputs)[0], tf.shape(inputs)[1]
        if inputs.shape[2] == self.num_atoms:   # always true, so every block adds a new token
            g = tf.tile(self.global_token, [b, v, 1, 1])
            x = tf.concat([g, inputs], axis=2)
        else:
            x = inputs
        t = x.shape[2]
        r = tf.reshape(x, [-1, t, self.feature_dim])
        q, k, val = tf.matmul(r, self.W_q), tf.matmul(r, self.W_k), tf.matmul(r, self.W_v)
        scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.cast(self.d_k, tf.float32))
        pad = tf.reduce_all(tf.equal(r, 0.0), axis=-1)
        pad = tf.concat([tf.zeros((tf.shape(pad)[0], 1), tf.bool), pad[:, 1:]], axis=1)
        pair = tf.logical_or(pad[:, :, tf.newaxis], pad[:, tf.newaxis, :])
        scores = tf.where(pair, tf.constant(-1e9, scores.dtype), scores)
        out = tf.matmul(tf.matmul(tf.nn.softmax(scores, axis=-1), val), self.W_o)
        out = self.norm(r + out)
        return tf.reshape(out, [b, v, t, self.feature_dim])


class LegacyFeedForward(layers.Layer):
    def __init__(self, d_model, d_ff=64, **kwargs):
        super().__init__(**kwargs)
        self.fc1 = layers.Dense(d_ff, activation="relu")
        self.fc2 = layers.Dense(d_model)
        self.norm = layers.LayerNormalization(axis=-1, epsilon=1e-6)

    def call(self, x):
        return self.norm(x + self.fc2(self.fc1(x)))


def legacy_encoder(atoms, num_blocks, d_k, d_ff):
    f = int(atoms.shape[-1])
    x = atoms
    for i in range(num_blocks):
        x = LegacyAttentionWithGlobalToken(d_k=d_k, d_v=f, name=f"legacy_attn_{i}")(x)
        x = LegacyFeedForward(f, d_ff, name=f"legacy_ffn_{i}")(x)
    return x[:, :, 0, :]


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

def dense_stack(x, n_hidden, width, n_out, reg, prefix):
    """Same as multiDense in the notebook, applied to the last axis."""
    kr = regularizers.l2(reg) if reg else None
    for i in range(n_hidden):
        x = layers.Dense(width, activation="relu", kernel_regularizer=kr, name=f"{prefix}_dense{i}")(x)
    return layers.Dense(n_out, name=f"{prefix}_out")(x)


def aggregate_views(w, e, aggregation):
    """Combine view embeddings e (B, V, F) into one molecule vector (B, F).
    weighted: sum_j w_j E_j (proposed); uniform: plain mean over real views; max: element-wise max over real views.
    Padded views have weight 0 and are ignored."""
    real = tf.cast(w > 0, e.dtype)                                    # (B, V)
    if aggregation == "weighted":
        return tf.einsum("bv,bvf->bf", w, e)
    if aggregation == "uniform":
        u = real / tf.maximum(tf.reduce_sum(real, axis=1, keepdims=True), 1.0)
        return tf.einsum("bv,bvf->bf", u, e)
    if aggregation == "max":
        return tf.reduce_max(e + (real[..., tf.newaxis] - 1.0) * 1e9, axis=1)
    raise ValueError(aggregation)


def build_model(n_atoms, n_features, n_targets=12, encoder="global", num_blocks=3, d_k=32, d_ff=64,
                baselayers=3, Nfeatures=12, endlayers=2, base_reg=0.0, end_reg=0.0, learning_rate=0.002,
                aggregation="weighted"):
    w_in = keras.Input((None,), name="weight_input")
    a_in = keras.Input((None, n_atoms, n_features), name="atom_input")

    if encoder == "legacy":
        h = legacy_encoder(a_in, num_blocks, d_k, d_ff)
    else:
        h = ViewEncoder(num_blocks, d_k, d_ff, readout=encoder, name="view_encoder")(a_in)   # (B, V, F)

    # Phi_represent: same dense network for every view (as parallelwrapper in the notebook)
    e = dense_stack(h, baselayers, n_features + Nfeatures, Nfeatures, base_reg, "represent")
    # combine the views: E = sum_j w_j E_j (or uniform / max for the ablations)
    E = layers.Lambda(lambda t: aggregate_views(t[0], t[1], aggregation), name=f"{aggregation}_aggregation")([w_in, e])
    # Phi_2: second network
    y = dense_stack(E, endlayers, Nfeatures + n_targets, n_targets, end_reg, "phi2")

    model = keras.Model([w_in, a_in], y, name=f"weighted_views_{encoder}")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=learning_rate), loss="mae")
    return model
