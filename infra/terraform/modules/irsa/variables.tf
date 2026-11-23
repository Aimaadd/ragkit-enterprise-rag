variable "name" {
  type = string
}

variable "oidc_provider_arn" {
  description = "ARN of the EKS cluster IAM OIDC provider."
  type        = string
}

variable "namespace" {
  type    = string
  default = "ragkit"
}

variable "service_account" {
  description = "ServiceAccount name created by the Helm chart (<release>-ragkit by default)."
  type        = string
  default     = "ragkit"
}

variable "policy_arns" {
  description = "Managed policies to attach (S3 access, ...)."
  type        = list(string)
  default     = []
}

variable "secret_arns" {
  description = "Secrets Manager secrets the pods may read (least privilege)."
  type        = list(string)
  default     = []
}

variable "kms_key_arns" {
  description = "KMS keys needed to decrypt those secrets."
  type        = list(string)
  default     = []
}

variable "tags" {
  type    = map(string)
  default = {}
}
