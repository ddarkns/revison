# News Sender — AWS Architecture & Viva Revision Notes

## 1. End-to-End Architecture Summary
Users access the **Next.js** frontend through an **Application Load Balancer (ALB)**, which routes API traffic (`/pipeline`, `/subscribe`, `/cron/*`) to stateless **FastAPI** containers running on **AWS ECS Fargate** (pulled from **Amazon ECR**). FastAPI stores scraped articles, AI summaries, and subscription timers in **Amazon RDS (PostgreSQL)**, while **Amazon EventBridge** periodically triggers `/cron/run-due` to scrape RSS feeds, summarize via OpenRouter, and deliver styled HTML digests over SMTP.

---

## 2. AWS Services Breakdown (What They Do & Why We Chose Them)

| AWS Service | Role in News Sender | Why We Chose It Over Alternatives |
| :--- | :--- | :--- |
| **Amazon ECR** *(Elastic Container Registry)* | Stores and versions our two Docker images (`news_sender-backend` and `news_sender-frontend`) privately inside AWS so ECS Fargate can pull them securely via IAM roles. | **Over Docker Hub in production:** Avoids external registry pull-rate limits, keeps images private within the same AWS region for faster container startup, and authenticates automatically via IAM without storing registry passwords in tasks. |
| **Amazon ECS + AWS Fargate** | **ECS** orchestrates our two services (FastAPI backend on port `8000` and Next.js frontend on port `3000`) and restarts failed tasks automatically; **Fargate** provides serverless compute so containers run without provisioning EC2 servers. | **Over Amazon EKS (Kubernetes) & raw EC2:** Avoids EKS's ~$73/month baseline control-plane fee and YAML/cluster overhead, while removing OS patching and server capacity management required on raw EC2 instances. |
| **Application Load Balancer (ALB)** | Acts as the single public entry point (`http://<ALB-DNS>`), performing path-based routing (sending `/pipeline`, `/subscribe`, and `/cron/*` to the FastAPI target group and `/` to the Next.js target group) and running `/health` checks. | **Over exposing container IPs directly:** Gives both frontend and backend a unified DNS endpoint behind one security perimeter, handles health checks seamlessly during container replacements, and supports HTTPS/TLS termination cleanly. |
| **Amazon RDS (PostgreSQL)** | Managed relational database persisting scraped articles (preventing duplicate URL scraping), AI summaries, daily digests, and active user subscriptions with `next_run_at` schedules. | **Over SQLite or self-hosted Postgres in a container:** Fargate containers have ephemeral storage—data inside a container is wiped whenever a task restarts or redeploys. RDS decouples state from compute with automated backups and private VPC security. |
| **Amazon EventBridge** | Cloud-native cron scheduler that sends periodic `POST /cron/run-due` requests through the ALB via an API Destination to trigger due email digests automatically. | **Over in-process Python schedulers (like APScheduler/Celery):** Keeps our FastAPI container completely stateless and horizontally scalable—if multiple Fargate tasks run or a task restarts, EventBridge fires once centrally without duplicate emails or missed jobs. |
| **Amazon CloudWatch & IAM** | **CloudWatch** captures stdout/stderr logs (`[SUCCESS] HTML Email sent...`) and container CPU/memory metrics; **IAM** enforces least-privilege permissions for ECR image pulls and task execution. | **Over manual SSH/log inspection:** Because Fargate has no underlying host to SSH into, CloudWatch provides centralized real-time debugging, while IAM roles avoid hardcoding AWS access keys inside application code. |

---

## 3. Why AWS ECS Fargate Instead of Kubernetes (Amazon EKS)?

If asked why we did not use Kubernetes:

* **No Control-Plane Fee vs. ~$73/Month Baseline:** Amazon EKS charges **$0.10 per cluster per hour (~$73/month)** just to run the Kubernetes control plane before any worker containers start (and up to **$0.60/hour, or ~$438/month**, under extended support), whereas ECS Fargate has **no control-plane fee** and bills strictly per second for the vCPU and memory our two containers use.
* **Right-Sized for a 2-Service Stateless App:** Our system has two stateless web containers (Next.js and FastAPI) backed by managed RDS and triggered by EventBridge. Kubernetes is built for large multi-team microservice fleets needing custom service meshes or multi-cloud portability—using it here adds unnecessary YAML manifests, ingress controllers, and cluster version upgrades without functional benefit.
* **True Serverless Container Operations:** With ECS Fargate, AWS manages host patching, scaling, and container orchestration natively alongside ALB target groups and CloudWatch logs, without maintaining EC2 worker node groups.
* **Clean Future Migration Path:** Both services are already packaged as standard Docker/OCI images in ECR, so migrating to EKS later would require zero application code changes—only Kubernetes deployment manifests if the system ever grew into dozens of microservices.

> **One-Sentence Viva Answer:**
> *"We chose AWS ECS Fargate over Kubernetes (EKS) because our architecture is a focused two-service stateless web app with managed RDS and EventBridge scheduling—Fargate gives us serverless container orchestration with native ALB and IAM integration while avoiding EKS's ~$73/month fixed control-plane cost and cluster maintenance overhead."*

---

## 4. Common Viva Follow-Up Questions

* **Why split compute (Fargate) from storage (RDS)?**
  Containers on Fargate are stateless and ephemeral. Keeping articles, summaries, and subscription schedules in Amazon RDS ensures we can redeploy new backend images or scale tasks without losing user subscriptions or scraped history.
* **Why use EventBridge instead of a Python background loop or cron inside FastAPI?**
  An internal timer stops if the container crashes and sends duplicate emails if multiple backend tasks run behind the load balancer. EventBridge decouples scheduling from compute, invoking `/cron/run-due` reliably as a single external trigger.
* **Why pass `NEXT_PUBLIC_API_URL` at Docker build time for the frontend?**
  Next.js compiles client-side `NEXT_PUBLIC_*` variables directly into the static JavaScript bundle during `npm run build`, so we pass the ALB DNS URL as a Docker `--build-arg` before pushing the frontend image to ECR so the browser sends API requests to the ALB instead of `localhost`.
