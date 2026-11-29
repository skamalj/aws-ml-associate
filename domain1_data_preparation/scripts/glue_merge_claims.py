import sys
from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext

args = getResolvedOptions(sys.argv, ["database", "output_path"])
glue_context = GlueContext(SparkContext.getOrCreate())

# Read both tables through the Glue Data Catalog (DynamicFrame -> Spark DataFrame).
claims = glue_context.create_dynamic_frame.from_catalog(database=args["database"], table_name="claims").toDF()
policies = glue_context.create_dynamic_frame.from_catalog(database=args["database"], table_name="policies").toDF()

merged = claims.join(policies, on="policy_id", how="left")
merged.write.mode("overwrite").partitionBy("region").parquet(args["output_path"])
print("rows written:", merged.count())
