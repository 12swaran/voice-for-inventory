import { useQuery } from "@tanstack/react-query"
import { get, type Message, type Option } from "@/lib/api"
import { useScope } from "@/lib/scope"

export type MessagesAnswer = {
  total: number
  page: number
  pages: number
  counts: Record<string, unknown>
  items: Message[]
  options: {
    stores: Option[]; teams: string[]; problems: string[]; severities: Option[]; channels: Option[]; languages: Option[]
    reviews: Option[]; first_day: string; last_day: string
  }
}

export type MessageFilters = Record<string, string | string[] | undefined>

export function useMessages(filters: MessageFilters, page: number, pageSize = 10) {
  const { week, region } = useScope()
  return useQuery({
    queryKey: ["messages", week, region, filters, page, pageSize],
    queryFn: () => get<MessagesAnswer>("/messages", { week, region, ...filters, page, page_size: pageSize }),
    enabled: !!week,
    placeholderData: (prev) => prev,
  })
}
