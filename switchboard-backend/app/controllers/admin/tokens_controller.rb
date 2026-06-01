# frozen_string_literal: true

module Admin
  class TokensController < BaseController
    PER_PAGE_DEFAULT = 50
    PER_PAGE_MAX = 100
    STATUSES = %w[active invalidated expired all].freeze

    def index
      unless valid_status_param?
        return render json: {
          error: "status must be one of: #{STATUSES.join(', ')}"
        }, status: :bad_request
      end

      scope = filtered_tokens
      page = [params[:page].to_i, 1].max
      per_page = normalize_per_page(params[:per_page])
      total = scope.count

      tokens = scope
        .order(updated_at: :desc)
        .offset((page - 1) * per_page)
        .limit(per_page)

      render json: {
        total_tokens: total,
        total_users: scope.distinct.count(:user_id),
        total_bots: scope.where.not(bot_slug: [nil, ""]).distinct.count(:bot_slug),
        tokens: tokens.map { |token| serialize_token(token) },
        meta: {
          page: page,
          per_page: per_page,
          total: total
        }
      }
    end

    def invalidate
      token = Auth::Token.find_by(token: params[:token])
      return head :not_found unless token

      invalidate_token!(token)
      head :no_content
    end

    def bulk_invalidate
      token_strings = bulk_token_strings
      if token_strings.nil?
        return render json: { error: "tokens must be an array" }, status: :bad_request
      end
      if token_strings.empty?
        return render json: { error: "tokens must not be empty" }, status: :bad_request
      end

      updated = 0
      not_found = 0

      token_strings.each do |token_string|
        record = Auth::Token.find_by(token: token_string)
        if record
          invalidate_token!(record)
          updated += 1
        else
          not_found += 1
        end
      end

      render json: {
        requested: token_strings.size,
        updated: updated,
        not_found: not_found
      }
    end

    private

    def filtered_tokens
      scope = Auth::Token.all
      scope = scope.where(user_id: params[:user_id]) if params[:user_id].present?
      scope = scope.where(bot_slug: params[:bot_slug]) if params[:bot_slug].present?

      case status_param
      when "active"
        scope.where(invalidated: false)
          .where("expires_at IS NULL OR expires_at > ?", Time.current)
      when "invalidated"
        scope.where(invalidated: true)
      when "expired"
        scope.where(invalidated: false)
          .where.not(expires_at: nil)
          .where("expires_at <= ?", Time.current)
      else
        scope
      end
    end

    def status_param
      params[:status].presence || "all"
    end

    def valid_status_param?
      STATUSES.include?(status_param)
    end

    def normalize_per_page(raw)
      per_page = raw.presence&.to_i || PER_PAGE_DEFAULT
      per_page.clamp(1, PER_PAGE_MAX)
    end

    def bulk_token_strings
      return nil unless params.key?(:tokens)

      raw = params[:tokens]
      return raw.map(&:to_s) if raw.is_a?(Array)

      nil
    end

    def invalidate_token!(token)
      token.update!(invalidated: true)
    end

    def serialize_token(token)
      {
        token: token.token,
        user_id: token.user_id,
        bot_slug: token.bot_slug,
        client_token: token.client_token,
        expires_at: epoch_ms(token.expires_at),
        invalidated: token.invalidated,
        updated_at: epoch_ms(token.updated_at)
      }
    end

    def epoch_ms(value)
      return nil if value.nil?
      return value if value.is_a?(Integer)

      (value.to_f * 1000).to_i
    end
  end
end
