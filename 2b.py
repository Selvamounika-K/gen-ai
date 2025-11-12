'''B) Train the same GAN model using three different learning rates (e.g., 0.01, 0.001, and
0.0001) to evaluate how the learning rate influences training dynamics. Record the generator
and discriminator losses, and observe the visual quality of the generated samples for
each configuration.
'''
lrs = [0.01, 0.001, 0.0001]
losses = []
for lr in lrs:
  g = tf.keras.Sequential([layers.Dense(784,activation='tanh',input_dim=100),
                           layers.Reshape((28,28,1))])
  d = tf.keras.Sequential([layers.Flatten(),
                           layers.Dense(1,activation='sigmoid')])
  d.compile(tf.keras.optimizers.Adam(lr), 'binary_crossentropy')
  d.trainable=False
  gan = tf.keras.Sequential([g,d])
  gan.compile(tf.keras.optimizers.Adam(lr), 'binary_crossentropy')
  for _ in range(5): 
    loss = gan.train_on_batch(np.random.normal(0,1,(16,100)), np.ones((16,1)))
  losses.append(loss)
  imgs = g(np.random.normal(0,1,(4,100)), training=False)
  plt.figure(figsize=(4,1))
  for i in range(4): plt.subplot(1,4,i+1); plt.imshow((imgs[i,:,:,0]+1)/2,cmap='gray'); plt.axis('off')
  plt.suptitle(f"LR={lr}, Loss={loss:.3f}")
  plt.show()
