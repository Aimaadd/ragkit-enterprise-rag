locals {
  prefix = "${var.name}-${var.environment}"

  tags = {
    Project     = "ragkit"
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

# One customer-managed key for data at rest (RDS, Redis, S3, Secrets Manager).
resource "aws_kms_key" "data" {
  description             = "ragkit ${var.environment} data at rest"
  enable_key_rotation     = true
  deletion_window_in_days = 30
}

resource "aws_kms_alias" "data" {
  name          = "alias/${local.prefix}-data"
  target_key_id = aws_kms_key.data.key_id
}

module "postgres" {
  source = "../../modules/postgres"

  name                       = local.prefix
  vpc_id                     = var.vpc_id
  subnet_ids                 = var.private_subnet_ids
  allowed_security_group_ids = [var.eks_node_security_group_id]
  instance_class             = var.db_instance_class
  multi_az                   = var.db_multi_az
  kms_key_arn                = aws_kms_key.data.arn
  tags                       = local.tags
}

module "raw_documents" {
  source = "../../modules/object_store"

  bucket_name = var.raw_bucket_name
  kms_key_arn = aws_kms_key.data.arn
  tags        = local.tags
}

module "redis" {
  source = "../../modules/redis"

  name                       = local.prefix
  vpc_id                     = var.vpc_id
  subnet_ids                 = var.private_subnet_ids
  allowed_security_group_ids = [var.eks_node_security_group_id]
  node_type                  = var.redis_node_type
  kms_key_arn                = aws_kms_key.data.arn
  auth_token                 = var.redis_auth_token
  tags                       = local.tags
}

module "secrets" {
  source = "../../modules/secrets"

  name_prefix = "ragkit/${var.environment}"
  kms_key_arn = aws_kms_key.data.arn
  tags        = local.tags
}

module "irsa" {
  source = "../../modules/irsa"

  name              = local.prefix
  oidc_provider_arn = var.eks_oidc_provider_arn
  namespace         = var.kubernetes_namespace
  service_account   = var.kubernetes_service_account
  policy_arns       = [module.raw_documents.access_policy_arn]
  secret_arns       = concat(values(module.secrets.arns), [module.postgres.master_secret_arn])
  kms_key_arns      = [aws_kms_key.data.arn]
  tags              = local.tags
}
