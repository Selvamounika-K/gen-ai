'''5) A) Implement neural style transfer based on the method by Gatys et al. Use small built-in or
custom content and style images (e.g., a geometric pattern and a simple photograph). Generate
and display the stylized output image.'''

import tensorflow as tf, matplotlib.pyplot as plt
tf.compat.v1.disable_eager_execution()
from tensorflow.keras.applications import vgg19
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np

def preprocess(img):
  img = tf.image.resize(img, (224,224))
  img = tf.keras.applications.vgg19.preprocess_input(img*255.0)
  return tf.expand_dims(img, 0)

content = tf.keras.utils.get_file('content.jpg',
 'https://tensorflow.org/example_images/YellowLabradorLooking_new.jpg')
style = tf.keras.utils.get_file('style.jpg',
 'https://tensorflow.org/example_images/Vassily_Kandinsky_1913_Composition_7.jpg')

content_img = preprocess(tf.image.convert_image_dtype(tf.io.decode_jpeg(tf.io.read_file(content)), tf.float32))
style_img = preprocess(tf.image.convert_image_dtype(tf.io.decode_jpeg(tf.io.read_file(style)), tf.float32))

extractor = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
outputs = [extractor.get_layer(n).output for n in ['block4_conv2','block1_conv1']]
feat_extractor = tf.keras.Model(extractor.input, outputs)

c_feat, s_feat = feat_extractor(content_img), feat_extractor(style_img)
gen = tf.Variable(content_img)

opt = tf.keras.optimizers.Adam(0.02)
for i in range(100):
  with tf.GradientTape() as tape:
    g_c, g_s = feat_extractor(gen)
    c_loss = tf.reduce_mean((g_c - c_feat[0])**2)
    s_loss = tf.reduce_mean((g_s - s_feat[1])**2)
    loss = c_loss + 1e-2 * s_loss
  grad = tape.gradient(loss, gen)
  opt.apply_gradients([(grad, gen)])
gen_img = tf.clip_by_value(gen[0], 0, 1)
plt.imshow(gen_img)
plt.axis('off')
plt.show()
