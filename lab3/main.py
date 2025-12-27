from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, udf
from pyspark.sql.functions import sum as spark_sum
from pyspark.sql.types import StringType


def show_clients_with_balance_above_90_percentile(spark, df):
    percentile_90 = df.approxQuantile("balance", [0.9], 0.01)[0]
    result = df.filter(df.Balance > percentile_90)

    print(f'90th Percentile Balance: {percentile_90}')
    print('Clients with balance above 90th percentile:')
    result.show()

def show_average_balance_by_credit_score(spark, df):
    print('Average balance by Credit Score:')
    result = df.groupBy('CreditScore') \
        .agg(avg('Balance').alias('Average balance')) \
        .orderBy('CreditScore')
    result.show()

    # Save the result to Parquet
    save_data_to_parquet(result, 'average_balance_by_credit_score.parquet')
    # Verify saving
    check_data_saved(spark, 'average_balance_by_credit_score.parquet')

def show_clients_with_more_than_400_transactions(spark, df):
    print('Clients with more than 400 transactions:')
    result = df.filter(df.Transactions > 400)
    result.show()

def show_total_balance(spark, df):
    print('Total balance:')
    result = df.agg(spark_sum('Balance').alias('Total Balance'))
    result.show()

def show_client_with_highest_balance(spark, df):
    print('Client with highest balance:')
    result = df.orderBy(col("Balance").desc()).limit(1)
    result.show()

    # Save the result to Parquet
    save_data_to_parquet(result, 'client_with_highest_balance.parquet')
    # Verify saving
    check_data_saved(spark, 'client_with_highest_balance.parquet')

def show_udf_classify_credit_category(df):
    def credit_category(score):
        if score >= 750:
            return "Excellent"
        elif score >= 650:
            return "Good"
        elif score >= 550:
            return "Average"
        else:
            return "Poor"
    
    print('Classifying credit scores into categories using UDF:')
    credit_category_udf = udf(credit_category, StringType())
    df_with_category = df.withColumn('CreditCategory', credit_category_udf(col('CreditScore')))
    df_with_category.show(10)

def load_data_from_csv(spark, file_path):
    df = spark.read.csv(file_path, header=True, inferSchema=True)

    print('Data loaded from CSV:')
    df.printSchema()

    print('first 10 rows:')
    df.show(10)

    return df

def check_data_saved(spark, file_path):
    check_df = spark.read.parquet(file_path)
    check_df.show()

def save_data_to_parquet(result, file_path):
    print(f'Data saved to Parquet at {file_path}')
    result.write.mode("overwrite").parquet(file_path)

def main():
    # Initialize Spark session
    spark = SparkSession.builder.appName('Average Salary Calculation') \
        .master('local[*]') \
        .getOrCreate()

    print('Spark Session initialized.')

    df = load_data_from_csv(spark, 'Zinkov.csv')
    show_clients_with_balance_above_90_percentile(spark, df)
    show_average_balance_by_credit_score(spark, df)
    show_clients_with_more_than_400_transactions(spark, df)
    show_total_balance(spark, df)
    show_client_with_highest_balance(spark, df)
    show_udf_classify_credit_category(df)

main()
input("Press Enter to terminate the Spark session...")