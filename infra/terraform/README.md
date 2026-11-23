# ragkit — Terraform skeleton

Reference infrastructure for the production profile (`config/ragkit.production.example.yaml`).
It is a **starting point**: review sizing, networking and compliance settings with your platform team.

```
modules/
  postgres/       RDS PostgreSQL 16 (pgvector-ready parameter group, TLS enforced, KMS, PITR)
  object_store/   S3 bucket for raw documents (SSE-KMS, versioning, public access blocked, TLS only)
  redis/          ElastiCache Redis replication group (TLS, at-rest encryption)
  secrets/        Secrets Manager entries (values are set out of band, never in Terraform state)
  irsa/           IAM role for the ragkit ServiceAccount on EKS (S3 + Secrets Manager, least privilege)
examples/
  aws/            composes the modules inside an existing VPC / EKS cluster (all passed as variables)
  scaleway/       short sovereign-hosting alternative (managed PostgreSQL, Object Storage, Redis)
```

```bash
cd examples/aws
cp terraform.tfvars.example terraform.tfvars   # fill in VPC / EKS identifiers
terraform init && terraform plan
```

After the first apply, enable the vector extension once per database:
`psql "$RAGKIT_PG_DSN" -c 'CREATE EXTENSION IF NOT EXISTS vector;'` (ragkit migrations also do it
when the role is allowed to). State must live in a remote, encrypted backend (S3 + DynamoDB lock).
