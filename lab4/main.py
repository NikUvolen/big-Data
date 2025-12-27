import json
from pprint import pprint
from pyspark import SparkConf, SparkContext

def get_java_version(spark):
    return spark._jvm.java.lang.System.getProperty('java.version')

def load_data_from_file(spark, file_path):
    rdd = spark.textFile(file_path)
    json_rdd = rdd.map(lambda line: json.loads(line))

    print('\nFirst 5 row from file:')
    for item in json_rdd.take(5):
        print(f'{item["user"]} | {item["date"]}')

    print(f'\nNumber of data sets: {json_rdd.count()}')

    return json_rdd

def map_text_to_words(json_rdd):
    words_rdd = (
        json_rdd
        .map(lambda x: x["text"])
        .flatMap(lambda text: text.lower().split())
    )

    print('\nFirst 10 words:')
    print(words_rdd.take(10))

    return words_rdd

def reduce_word_count(words_rdd):
    word_pairs = words_rdd.map(lambda word: (word, 1))
    word_count_rdd = word_pairs.reduceByKey(lambda a, b: a + b)

    print("\nWord count examples:")
    pprint(word_count_rdd.take(10))

    return word_count_rdd

def filter_words(words_rdd):
    filtered_rdd = words_rdd.filter(lambda word: len(word) > 3)

    print("\nFirst 10 filtered words:")
    print(filtered_rdd.take(10))

    return filtered_rdd

def group_words_by_first_letter(words_rdd):
    grouped_rdd = (
        words_rdd
        .map(lambda word: (word[0], word))
        .groupByKey()
        .mapValues(list)
    )

    print("\nWords grouped by first letter:")
    for key, values in grouped_rdd.take(5):
        print(key, values[:5])

    return grouped_rdd

def aggregate_unique_words(words_rdd):
    unique_words_rdd = (
        words_rdd
        .map(lambda word: (word[0], word))
        .aggregateByKey(
            set(),
            lambda acc, value: acc | {value},
            lambda acc1, acc2: acc1 | acc2
        )
    )

    print("\nUnique words count by first letter:")
    for key, values in unique_words_rdd.take(5):
        print(key, len(values))

    return unique_words_rdd


import json
from pprint import pprint
from pyspark import SparkConf, SparkContext

def get_java_version(spark):
    return spark._jvm.java.lang.System.getProperty('java.version')

def load_data_from_file(spark, file_path):
    rdd = spark.textFile(file_path)
    json_rdd = rdd.map(lambda line: json.loads(line))

    print('\nFirst 5 row from file:')
    for item in json_rdd.take(5):
        print(f'{item["user"]} | {item["date"]}')

    print(f'\nNumber of data sets: {json_rdd.count()}')

    return json_rdd

def map_text_to_words(json_rdd):
    words_rdd = (
        json_rdd
        .map(lambda x: x["text"])
        .flatMap(lambda text: text.lower().split())
    )

    print('\nFirst 10 words:')
    print(words_rdd.take(10))

    return words_rdd

def reduce_word_count(words_rdd):
    word_pairs = words_rdd.map(lambda word: (word, 1))
    word_count_rdd = word_pairs.reduceByKey(lambda a, b: a + b)

    print("\nWord count examples:")
    pprint(word_count_rdd.take(10))

    return word_count_rdd

def filter_words(words_rdd):
    filtered_rdd = words_rdd.filter(lambda word: len(word) > 3)

    print("\nFirst 10 filtered words:")
    print(filtered_rdd.take(10))

    return filtered_rdd

def group_words_by_first_letter(words_rdd):
    grouped_rdd = (
        words_rdd
        .map(lambda word: (word[0], word))
        .groupByKey()
        .mapValues(list)
    )

    print("\nWords grouped by first letter:")
    for key, values in grouped_rdd.take(5):
        print(key, values[:5])

    return grouped_rdd

def aggregate_unique_words(words_rdd):
    unique_words_rdd = (
        words_rdd
        .map(lambda word: (word[0], word))
        .aggregateByKey(
            set(),
            lambda acc, value: acc | {value},
            lambda acc1, acc2: acc1 | acc2
        )
    )

    print("\nUnique words count by first letter:")
    for key, values in unique_words_rdd.take(5):
        print(key, len(values))

    return unique_words_rdd


def compare_rdd_vs_df(sc, json_rdd, word_count_rdd, file_path):
    import time
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import explode, split, col, lower

    def measure_time(func):
        start_time = time.time()
        func()
        end_time = time.time()
        return end_time - start_time

    spark = SparkSession.builder.getOrCreate()

    # ---- RDD ----
    rdd_time = measure_time(lambda: word_count_rdd.collect())

    # ---- DataFrame ----
    df = spark.read.json(file_path)

    df_words = (
        df.select(explode(split(lower(col("text")), " ")).alias("word"))
          .filter(col("word").isNotNull())
          .filter(col("word") != "")
    )

    df_word_count = df_words.groupBy("word").count()

    df_time = measure_time(lambda: df_word_count.collect())

    print(f"\nTime taken for RDD word count: {rdd_time:.4f} seconds")
    print(f"Time taken for DataFrame word count: {df_time:.4f} seconds")

def optimize_wordcount_rdd(filtered_words_rdd):
    import time

    def measure_time(func):
        start = time.time()
        func()
        end = time.time()
        return end - start

    # 1) Базовый вариант WordCount (без оптимизаций)
    baseline_rdd = (
        filtered_words_rdd
        .map(lambda w: (w, 1))
        .reduceByKey(lambda a, b: a + b)
    )

    baseline_time = measure_time(lambda: baseline_rdd.collect())
    print(f"Baseline RDD WordCount time: {baseline_time:.4f} sec")

    # 2) Оптимизированный вариант (repartition + cache)
    optimized_input = filtered_words_rdd.repartition(8)
    optimized_input.cache()
    optimized_input.count()  # материализация кэша

    optimized_rdd = (
        optimized_input
        .map(lambda w: (w, 1))
        .reduceByKey(lambda a, b: a + b)
    )

    optimized_time = measure_time(lambda: optimized_rdd.collect())
    print(f"Optimized RDD WordCount time: {optimized_time:.4f} sec")

    return baseline_time, optimized_time

def main():
    conf = SparkConf() \
        .setAppName('Lab4_MapReduce_RDD') \
        .setMaster('local[*]')

    # Инициализация SparkContext
    sc = SparkContext(conf=conf)

    print('\nSparkContext successfully created.')
    print(f'Java version: {get_java_version(sc)}\n')

    JSON_PATH = './variant_09_social_posts.jsonl'

    rdd = load_data_from_file(sc, JSON_PATH) 
    words_rdd = map_text_to_words(rdd)
    filtered_words_rdd = filter_words(words_rdd)
    reduce_word_rdd = reduce_word_count(filtered_words_rdd)
    group_words_by_first_letter(filtered_words_rdd)
    aggregate_unique_words(filtered_words_rdd)

    compare_rdd_vs_df(sc, rdd, reduce_word_rdd, JSON_PATH)
    optimize_wordcount_rdd(filtered_words_rdd)

main()
input('Press Enter to exit...')
