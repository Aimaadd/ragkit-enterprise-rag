output "bucket" {
  value = aws_s3_bucket.this.bucket
}

output "bucket_arn" {
  value = aws_s3_bucket.this.arn
}

output "kms_key_arn" {
  value = local.kms_key_arn
}

output "access_policy_arn" {
  description = "IAM policy granting the application read/write on the bucket (attach to the IRSA role)."
  value       = aws_iam_policy.access.arn
}
