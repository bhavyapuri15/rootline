import { Link } from 'react-router'
import { Empty } from '@/components/ui/States'

export function NotFoundPage() {
  return (
    <Empty title="Page not found">
      <Link to="/diagnose" className="text-primary hover:underline">
        Go to Diagnose
      </Link>
    </Empty>
  )
}
