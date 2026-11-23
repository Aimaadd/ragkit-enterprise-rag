variable "region" {
  description = "AWS region (an EU region for GDPR / data residency)."
  type        = string
  default     = "eu-west-3"
}

variable "environment" {
  type    = string
  default = "prod"
}

variable "name" {
  description = "Name prefix for every resource."
  type        = string
  default     = "ragkit"
}

# --- existing network and cluster (referenced, not created) ---

variable "vpc_id" {
  type = string
}

variable "private_subnet_ids" {
  description = "Private subnets in at least two AZs for RDS and ElastiCache."
  type        = list(string)
}

variable "eks_node_security_group_id" {
  description = "Security group of the EKS nodes (or pods) that run ragkit; granted access to PostgreSQL and Redis."
  type        = string
}

variable "eks_oidc_provider_arn" {
  description = "IAM OIDC provider of the EKS cluster (for the ragkit ServiceAccount role)."
  type        = string
}

variable "kubernetes_namespace" {
  type    = string
  default = "ragkit"
}

variable "kubernetes_service_account" {
  type    = string
  default = "ragkit"
}

# --- sizing ---

variable "raw_bucket_name" {
  description = "Globally unique S3 bucket name for raw documents."
  type        = string
}

variable "db_instance_class" {
  type    = string
  default = "db.r6g.large"
}

variable "db_multi_az" {
  type    = bool
  default = true
}

variable "redis_node_type" {
  type    = string
  default = "cache.t4g.small"
}

variable "redis_auth_token" {
  description = "Redis AUTH token (>= 16 chars). Provide with TF_VAR_redis_auth_token from your secret store."
  type        = string
  sensitive   = true
}
