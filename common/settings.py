"""Your settings for the practice notebooks. EDIT THIS FILE; every notebook picks it up.

Each notebook starts with `from common import utils as U`, and `utils` reads this file first.
A value set here **overrides** the matching environment variable. Leave a value as None to
fall back to the environment variable, and then to the default shown in the comment.

After changing this file, restart the notebook kernel (Kernel -> Restart) so it is read again.
"""

# AWS CLI profile to use (a name from ~/.aws/config or ~/.aws/credentials), for example "sandbox".
# Overrides the AWS_PROFILE and AWS_DEFAULT_PROFILE environment variables (both are set to this
# value). When a profile is set here, access keys found in the environment (AWS_ACCESS_KEY_ID ...)
# are ignored, so the profile really is the one in use.
# To keep your profile name out of git, leave this as None and put the name in a one-line file
# `.aws_profile` in the repo root (ignored by git). That file is used when this value is None.
AWS_PROFILE = None

# Region for everything. Overrides AWS_REGION / AWS_DEFAULT_REGION.
# Default: the profile's region, else "us-east-1".
AWS_REGION = None

# Name of the practice S3 bucket. Overrides SAFEDRIVE_BUCKET.
# Default: "safedrive-mla-<account>-<region>".
BUCKET = None

# ARN of the service role the notebooks pass to AWS services. Overrides SAFEDRIVE_ROLE_ARN.
# Default: the role "safedrive-practice-role" created by the setup notebook.
ROLE_ARN = None

# True runs the cells marked with a lock (costly: fine-tuning, GPU endpoints, provisioned throughput).
# Overrides RUN_EXPENSIVE. Default: False.
RUN_EXPENSIVE = None

# Bedrock model IDs. Override the SAFEDRIVE_*_MODEL environment variables.
# Defaults: Amazon Nova Lite / Micro / Pro inference profiles and Titan Text Embeddings V2.
TEXT_MODEL = None
SMALL_MODEL = None
LARGE_MODEL = None
EMBED_MODEL = None
