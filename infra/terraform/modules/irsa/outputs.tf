output "role_arn" {
  description = "Annotate the ServiceAccount with eks.amazonaws.com/role-arn=<this value>."
  value       = aws_iam_role.this.arn
}
