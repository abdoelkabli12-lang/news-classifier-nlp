
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
def train_model(model, x_train, y_train, x_val, y_val, callbacks=None, epochs=10, batch_size=32):
  history = model.fit(
    x_train, 
    y_train, 
    validation_data=(x_val, y_val), 
    batch_size=batch_size, 
    epochs=epochs, 
    callbacks=callbacks
    )
  return history
  
def evaluate_model(model, x_test, y_test):
  results = model.evaluate(
    x_test,
    y_test,
    verbose=1
  )
  return results

def save_model(model, filepath):
  model.save(filepath)
  
  
def build_callbacks(filepath):
  early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
  )
  
  model_checkpoint = ModelCheckpoint(
    monitor='val_loss',
    filepath=filepath,
    save_best_only=True
  )
  
  reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
  )
  
  callbacks = [early_stopping, reduce_lr, model_checkpoint]
  
  return callbacks