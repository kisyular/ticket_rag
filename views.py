"""
Django views for RAG-powered ticket search
"""
from django.shortcuts import render
from django.http import JsonResponse
from django.views import View
from django.contrib.auth.decorators import login_required
from django.utils.decorators import method_decorator
from tickets.rag_service import TicketRAGService
from tickets.llm_service import LocalLLMService, MockLLMService
from django.db.models import Q
from tickets.models import Ticket
import json
import logging

logger = logging.getLogger(__name__)

MAX_RESULTS = 50


def visible_ticket_ids(user):
    """Ticket ids the user may see, or None (no restriction) for staff."""
    if user.is_staff:
        return None
    tickets = Ticket.objects.filter(
        Q(created_by=user)
        | Q(assigned_to=user)
        | Q(cc_admins=user)
        | Q(cc_non_admins=user)
    )
    return [str(pk) for pk in tickets.order_by().values_list('pk', flat=True).distinct()]


@method_decorator(login_required, name='dispatch')
class TicketSearchRAGView(View):
    """
    View for RAG-powered natural language ticket search
    """
    
    def get(self, request):
        """Render the search interface"""
        return render(request, 'tickets/rag_search.html')
    
    def post(self, request):
        """Handle search queries"""
        try:
            # Parse request
            try:
                data = json.loads(request.body)
                n_results = int(data.get('n_results', 5))
            except (ValueError, TypeError, AttributeError):
                return JsonResponse({'error': 'Invalid request'}, status=400)
            n_results = max(1, min(n_results, MAX_RESULTS))
            query = data.get('query', '')
            filter_status = data.get('filter_status')
            filter_priority = data.get('filter_priority')
            use_llm = data.get('use_llm', False)  # Whether to use LLM for generation
            
            if not query:
                return JsonResponse({'error': 'Query is required'}, status=400)
            
            # Initialize services
            rag_service = TicketRAGService()
            
            # Search for relevant tickets
            results = rag_service.search_tickets(
                query=query,
                n_results=n_results,
                filter_status=filter_status,
                filter_priority=filter_priority,
                allowed_ticket_ids=visible_ticket_ids(request.user)
            )
            
            # Prepare response
            response_data = {
                'query': query,
                'results': results,
                'total_found': len(results)
            }
            
            # Optionally generate answer using LLM
            if use_llm and results:
                try:
                    llm_service = MockLLMService()  # Use mock by default
                    # llm_service = LocalLLMService()  # Uncomment if Ollama is running
                    
                    answer = llm_service.generate_answer(query, results)
                    response_data['generated_answer'] = answer
                except Exception:
                    logger.exception("Answer generation failed")
                    response_data['llm_error'] = 'Answer generation failed'
            
            return JsonResponse(response_data)
            
        except Exception:
            logger.exception("Ticket request failed")
            return JsonResponse({'error': 'Internal server error'}, status=500)


@method_decorator(login_required, name='dispatch')
class TicketRAGStatsView(View):
    """
    View to get RAG system statistics
    """
    
    def get(self, request):
        try:
            rag_service = TicketRAGService()
            stats = rag_service.get_collection_stats()
            return JsonResponse(stats)
        except Exception:
            logger.exception("Ticket request failed")
            return JsonResponse({'error': 'Internal server error'}, status=500)
