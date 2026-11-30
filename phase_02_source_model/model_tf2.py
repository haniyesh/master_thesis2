"""TF 2 / Keras-3 implementation of the authors' MGI-CNN proposed model.
Inputs are three NHWC tensors [batch,20,20,6] in bottom/middle/top order.
"""
import tensorflow as tf


def conv_block(x, filters, name, paper_settings=False):
    kernel_init = (tf.keras.initializers.GlorotUniform() if paper_settings else
                   tf.keras.initializers.TruncatedNormal(stddev=1e-3))
    x = tf.keras.layers.Conv2D(
        filters, 3, strides=1, padding='same', use_bias=True,
        kernel_initializer=kernel_init,
        bias_initializer='zeros', name=f'{name}_conv')(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name=f'{name}_bn')(x)
    if paper_settings:
        return tf.keras.layers.ReLU(name=f'{name}_relu')(x)
    return tf.keras.layers.LeakyReLU(negative_slope=0.2, name=f'{name}_lrelu')(x)


def gfe(x1, x2, x3, prefix, paper_settings=False):
    x = conv_block(x1, 64, f'{prefix}_b1c1', paper_settings)
    x = conv_block(x, 64, f'{prefix}_b1c2', paper_settings)
    x = tf.keras.layers.Concatenate(name=f'{prefix}_cat2')([x2, x])
    x = conv_block(x, 128, f'{prefix}_b2c1', paper_settings)
    x = conv_block(x, 128, f'{prefix}_b2c2', paper_settings)
    x = tf.keras.layers.Concatenate(name=f'{prefix}_cat3')([x3, x])
    x = conv_block(x, 192, f'{prefix}_b3c1', paper_settings)
    x = conv_block(x, 192, f'{prefix}_b3c2', paper_settings)
    x = tf.keras.layers.MaxPool2D(pool_size=3, strides=2, padding='same', name=f'{prefix}_pool1')(x)
    x = conv_block(x, 256, f'{prefix}_b4c1', paper_settings)
    x = conv_block(x, 256, f'{prefix}_b4c2', paper_settings)
    return x


def build_mgi_cnn(dropout=0.5, paper_settings=False):
    bottom = tf.keras.Input((20, 20, 6), name='bottom')
    middle = tf.keras.Input((20, 20, 6), name='middle')
    top = tf.keras.Input((20, 20, 6), name='top')
    # The original calls GFE twice; each call has independent weights.
    zi = gfe(bottom, middle, top, 'zoom_in', paper_settings)
    zo = gfe(top, middle, bottom, 'zoom_out', paper_settings)
    x = tf.keras.layers.Add(name='elementwise_stream_fusion')([zi, zo])
    x = tf.keras.layers.MaxPool2D(pool_size=3, strides=2, padding='same', name='classifier_pool')(x)
    x = conv_block(x, 512, 'head_conv1', paper_settings)
    x = conv_block(x, 512, 'head_conv2', paper_settings)
    x = tf.keras.layers.Flatten(name='flatten')(x)
    x = tf.keras.layers.Dropout(dropout, name='head_dropout1')(x)
    dense_init = (tf.keras.initializers.GlorotUniform() if paper_settings else
                  tf.keras.initializers.TruncatedNormal(stddev=1e-3))
    x = tf.keras.layers.Dense(1024, kernel_initializer=dense_init, name='fc1')(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name='fc1_bn')(x)
    x = tf.keras.layers.ReLU(name='fc1_relu')(x) if paper_settings else tf.keras.layers.LeakyReLU(negative_slope=0.2, name='fc1_lrelu')(x)
    x = tf.keras.layers.Dropout(dropout, name='head_dropout2')(x)
    dense_init = (tf.keras.initializers.GlorotUniform() if paper_settings else
                  tf.keras.initializers.TruncatedNormal(stddev=1e-3))
    x = tf.keras.layers.Dense(1024, kernel_initializer=dense_init, name='fc2')(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name='fc2_bn')(x)
    x = tf.keras.layers.ReLU(name='fc2_relu')(x) if paper_settings else tf.keras.layers.LeakyReLU(negative_slope=0.2, name='fc2_lrelu')(x)
    dense_init = (tf.keras.initializers.GlorotUniform() if paper_settings else
                  tf.keras.initializers.TruncatedNormal(stddev=1e-3))
    x = tf.keras.layers.Dense(1, kernel_initializer=dense_init, name='logit_dense')(x)
    logits = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name='logit_bn')(x)
    return tf.keras.Model([bottom, middle, top], logits, name='MGI_CNN')
