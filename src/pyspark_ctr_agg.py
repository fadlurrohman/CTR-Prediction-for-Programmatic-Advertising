import argparse
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main():
    parser = argparse.ArgumentParser(description="PySpark CTR aggregation demo")
    parser.add_argument("--input", type=str, default="data/ctr_logs.csv")
    parser.add_argument("--output_parquet", type=str, default="data/ctr_agg_campaign.parquet")
    parser.add_argument("--output_csv", type=str, default="data/ctr_agg_campaign.csv")
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("CTR_PySpark_Aggregation")
        .getOrCreate()
    )

    df = spark.read.option("header", True).option("inferSchema", True).csv(args.input)

    agg = (
        df.groupBy("campaign_id", "country", "device", "slot")
          .agg(
              F.count("*").alias("impressions"),
              F.sum("clicked").alias("clicks"),
              F.avg("clicked").alias("ctr"),
              F.avg("bid_price").alias("avg_bid_price"),
              F.avg("floor_price").alias("avg_floor_price"),
          )
          .orderBy(F.desc("ctr"))
    )

    out_parquet = Path(args.output_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    agg.write.mode("overwrite").parquet(str(out_parquet))

    out_csv = Path(args.output_csv)
    tmp_dir = out_csv.parent / "_tmp_ctr_agg_campaign"
    agg.coalesce(1).write.mode("overwrite").option("header", True).csv(str(tmp_dir))

    # Move single CSV part to desired location
    for p in tmp_dir.glob("part-*.csv"):
        p.rename(out_csv)
    for p in tmp_dir.glob("*"):
        try:
            p.unlink()
        except Exception:
            pass
    try:
        tmp_dir.rmdir()
    except Exception:
        pass

    print(f"Saved aggregated CTR by campaign to {out_parquet} and {out_csv}")

    spark.stop()


if __name__ == "__main__":
    main()
