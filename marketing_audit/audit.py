"""Small reusable PySpark DataFrame audit helper."""
def add_marketing_audit_columns(df):
    from pyspark.sql import functions as F
    return df.withColumn(
        "total_spend",
        F.col("tv_spend") + F.col("search_spend") +
        F.col("social_spend") + F.col("display_spend")
    )
