'''B) Use a custom content image (such as a photo from your local system) and a simple style
image (e.g., sketch or texture). Apply neural style transfer and visualize how the style features
are applied to the content image.'''

import tensorflow_hub as hub, tensorflow as tf, matplotlib.pyplot as plt

hub_model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

def load_img(path):
  img = tf.io.decode_image(tf.io.read_file(path))
  img = tf.image.convert_image_dtype(img, tf.float32)
  return tf.image.resize(img, (256,256))[tf.newaxis, :]

content = load_img('your_content.jpg')
style = load_img('your_style.jpg')
stylized = hub_model(tf.constant(content), tf.constant(style))[0]
plt.imshow(stylized[0])
plt.axis('off')
plt.show()
