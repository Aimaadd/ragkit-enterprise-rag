variable "bucket_name" {
  description = "Globally unique bucket name for raw documents."
  type        = string
}

variable "kms_key_arn" {
  description = "Existing KMS key; when null a dedicated key is created."
  type        = string
  default     = null
}

variable "noncurrent_version_expiration_days" {
  description = "Old object versions are deleted after this delay (document versions live in the metadata store)."
  type        = number
  default     = 90
}

variable "force_destroy" {
  type    = bool
  default = false
}

variable "tags" {
  type    = map(string)
  default = {}
}
