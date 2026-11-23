output "postgres_endpoint" {
  value = module.postgres.endpoint
}

output "postgres_master_secret_arn" {
  description = "Build RAGKIT_PG_DSN from this secret and store it in the `connectors`/`app` secret."
  value       = module.postgres.master_secret_arn
}

output "raw_bucket" {
  value = module.raw_documents.bucket
}

output "redis_endpoint" {
  value = module.redis.primary_endpoint
}

output "secret_arns" {
  value = module.secrets.arns
}

output "service_account_role_arn" {
  description = "Helm: serviceAccount.annotations.\"eks.amazonaws.com/role-arn\"."
  value       = module.irsa.role_arn
}
