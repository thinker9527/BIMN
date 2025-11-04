
import tensorflow as tf
import numpy as np

layers = tf.keras.layers
losses = tf.keras.losses


class GHMCLoss(layers.Layer):
    """
    TODO: debug these codes
    Use GHM Loss in one stage object detection.
    Unit Region Approximation:
        devide gradients into num_bins bins.
    """
    def __init__(self, bins=10):
        super(GHMCLoss, self).__init__()
        # devide gradients into self.bins bins
        self.bins = bins


        self.packages = tf.range(self.bins + 1, dtype=tf.float32) / self.bins
        self.packages = tf.tensor_scatter_nd_add(self.packages, [[self.bins]], [1e-6])

    def __call__(self, class_labels, class_logits, label_weights):
        """Calculate GHM CLoss

        Args:
            class_labels:  [int]     (batch, h, w, num_anchors * num_classes)
            class_logits:  [float32] (batch, h, w, num_anchors * num_classes)
            label_weights: [float32] (batch, h, w, num_anchors * num_classes)

        Returns:
            class_losses

        """
        class_probs = tf.sigmoid(class_logits)
        probs_norm = tf.where(tf.equal(class_labels, 1), 1 - class_probs, class_probs)
        total_num = tf.maximum(tf.reduce_sum(label_weights), 1.0)

        valid = label_weights > 0
        beta = tf.zeros_like(probs_norm)
        # the counter of valid bins
        n = 0

        for i in range(self.bins):
            ids = (probs_norm >= self.packages[i]) & (probs_norm < self.packages[i+1]) & valid
            # bool to int
            ids = tf.cast(ids, dtype=tf.float32)
            num_ids = tf.reduce_sum(ids)
            if num_ids > 0:
                ids_non_zero = tf.where(ids)
                beta = tf.tensor_scatter_nd_update(beta, ids_non_zero,
                                                   tf.ones(shape=(tf.shape(ids_non_zero)[0],), dtype=tf.float32)
                                                   * total_num / num_ids)
                n += 1

        # calculate loss
        if n > 0:
            beta = beta / n
        class_losses = tf.nn.sigmoid_cross_entropy_with_logits(class_labels, class_logits) * beta
        class_losses = tf.reduce_sum(class_losses)

        return class_losses / total_num


# ghm_weights = GHMCLoss(bins=10)
#
#
# predict=tf.compat.v1.random_normal((1, 71, 71, 64)),
# target=tf.compat.v1.random_normal((1, 71, 71, 64)),
# valid_mask=tf.compat.v1.random_normal((1, 71, 71, 64))
# loss = ghm_weights(target,predict,valid_mask)
# print(loss)