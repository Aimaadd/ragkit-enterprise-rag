variable "name_prefix" {
  description = "Prefix for secret names, e.g. ragkit/prod."
  type        = string
}

variable "secret_names" {
  description = "Secrets to create (empty shells). Set their values with `aws secretsmanager put-secret-value` or an external-secrets pipeline so they never enter Terraform state."
  type        = set(string)
  default = [
    "oidc-client-secret",
    "llm-api-keys",
    "langfuse",
    "connectors",
  ]
}

variable "kms_key_arn" {
  type = string
}

variable "recovery_window_in_days" {
  type    = number
  default = 14
}

variable "tags" {
  type    = map(string)
  default = {}
}
