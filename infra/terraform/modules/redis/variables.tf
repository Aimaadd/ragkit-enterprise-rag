variable "name" {
  type = string
}

variable "vpc_id" {
  type = string
}

variable "subnet_ids" {
  type = list(string)
}

variable "allowed_security_group_ids" {
  type = list(string)
}

variable "node_type" {
  type    = string
  default = "cache.t4g.small"
}

variable "num_cache_clusters" {
  description = "Primary + replicas (2 = automatic failover across AZs)."
  type        = number
  default     = 2
}

variable "kms_key_arn" {
  type = string
}

variable "auth_token" {
  description = "Redis AUTH token (>= 16 chars). Pass it from a secret store, never commit it."
  type        = string
  sensitive   = true
}

variable "tags" {
  type    = map(string)
  default = {}
}
