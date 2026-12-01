"""Unit V optional: PySpark ETL/audit job. Run only after installing PySpark."""
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

def main():
    spark = SparkSession.builder.appName("MarketingMixAudit").getOrCreate()
    df = spark.read.option("header", True).option("inferSchema", True).csv("data/marketing_data.csv")
    window = Window.partitionBy("region").orderBy("date")
    audited = (
        df.withColumn("total_spend",
            F.col("tv_spend") + F.col("search_spend") +
            F.col("social_spend") + F.col("display_spend"))
          .withColumn("previous_sales", F.lag("sales").over(window))
          .withColumn("sales_change", F.col("sales") - F.col("previous_sales"))
    )
    audited.explain(True)  # Catalyst logical and physical plan inspection
    audited.show(truncate=False)
    audited.write.mode("overwrite").parquet("outputs/spark_marketing_audit")
    spark.stop()

if __name__ == "__main__":
    main()
