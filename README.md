Using TFRecords for Efficient Training in TensorFlow

This project demonstrates how to convert tabular data (CSV) into TFRecord format, parse it back into usable tensors, and train a TensorFlow model efficiently.

Why TFRecords?

When working with large datasets, CSV or plain text formats become slow because:

Each training step requires repeatedly parsing text.

Converting text to floats introduces overhead.

Disk I/O is inefficient for large files.

TFRecord solves this problem by storing data in a binary format.

Faster reads (no text parsing).

Compact size on disk.

Directly compatible with tf.data pipelines.

Ideal for large-scale training (especially on GPUs/TPUs).

Workflow
1. Serialize data into TFRecords

Each row from the dataset is converted into a tf.train.Example and stored in a .tfrecord file.

with tf.io.TFRecordWriter("my_tf_record.tfrecord") as writer:
    for _, row in df.iterrows():
        features = {
            col: tf.train.Feature(float_list=tf.train.FloatList(value=[row[col]]))
            for col in df.columns
        }
        example = tf.train.Example(features=tf.train.Features(feature=features))
        writer.write(example.SerializeToString())

2. Define the schema for parsing

Each feature is defined with its data type and shape.

feature_description = {
    col: tf.io.FixedLenFeature([], tf.float32) for col in df.columns
}

3. Parse serialized records

Convert serialized bytes back into tensors.

def parse_example(example_proto):
    parsed = tf.io.parse_single_example(example_proto, feature_description)
    label = parsed["MedianHouseValue"]
    features = {k: v for k, v in parsed.items() if k != "MedianHouseValue"}
    values = tf.stack(list(features.values()), axis=-1)
    return values, label

4. Build an efficient input pipeline

Shuffle to randomize examples.

Batch for mini-batch training.

Prefetch to keep GPU/CPU busy.

tf_data = tf.data.TFRecordDataset("my_tf_record.tfrecord")
tf_data = tf_data.map(parse_example)
tf_data = tf_data.shuffle(buffer_size=10000)
tf_data = tf_data.batch(32).prefetch(tf.data.AUTOTUNE)

Benefits of This Pipeline

Speed: Faster data loading than CSV.

Scalability: Works seamlessly with large datasets and distributed training.

Flexibility: Supports mixed data types (images, text, numerical features).

Integration: Designed for TensorFlow's tf.data API.

When to Use TFRecords

Datasets too large for memory.

Training on GPUs/TPUs where input bottlenecks slow down computation.

Production pipelines where reproducibility and efficiency matter.

For small datasets, CSV is fine. For medium to large-scale training, TFRecord is the preferred format.
