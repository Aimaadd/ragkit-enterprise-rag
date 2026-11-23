resource "aws_secretsmanager_secret" "this" {
  for_each                = var.secret_names
  name                    = "${var.name_prefix}/${each.value}"
  kms_key_id              = var.kms_key_arn
  recovery_window_in_days = var.recovery_window_in_days
  tags                    = var.tags
}
